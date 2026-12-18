"""The complete chatbot: retrieval, generation and the grounding check.

``Chatbot.ask`` returns a ``Reply``. Iterate it to receive the text as it is produced
(for streaming in the UI), or call ``collect()`` for the finished result.

What produces the text depends on the turn:

* Greetings, clarifying questions and "not found" messages come from templates. They
  need no language model, and a template cannot get a price wrong.
* Turns with real products to discuss go to the LLM when one is configured. The reply
  is checked against the products afterwards; if it fails, or the call fails, the
  template reply is used instead.
* With no LLM configured everything is a template reply.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence

import pandas as pd

from techbot.conversation import ConversationState
from techbot.generation.fallback import render
from techbot.generation.guard import check_reply, known_names
from techbot.generation.llm import LLMClient, LLMError, create_llm
from techbot.generation.prompts import build_messages, needs_llm, resolve_language
from techbot.models import ChatResult
from techbot.pipeline import Pipeline, TurnPlan
from techbot.retrieval.index import Encoder
from techbot.settings import RETRIEVAL_TOP_K, Settings

logger = logging.getLogger(__name__)

TEMPLATE_BACKEND = "template"


class Reply:
    """A reply that is produced while you iterate it.

    ``for chunk in reply`` (or ``st.write_stream(reply)``) yields text as it arrives.
    When iteration ends, ``text`` is the final reply. If ``replaced`` is true, that
    text differs from what was streamed, because the grounding check rejected the
    LLM's answer after it had been shown, and the UI should display ``text`` instead.
    """

    def __init__(
        self,
        plan: TurnPlan,
        language: str,
        history: Sequence[tuple[str, str]],
        backend: str,
        source: Callable[[Reply], Iterator[str]],
    ) -> None:
        self.plan = plan
        self.language = language
        self.history = history
        self.backend = backend  # "template" or e.g. "groq:openai/gpt-oss-120b"
        self.text = ""
        self.grounded = True  # False when the guard rejected the LLM's reply
        self.replaced = False
        self.llm_error: LLMError | None = None
        self.issues: tuple[str, ...] = ()
        self.done = False
        self._source = source
        self._started = False

    def __iter__(self) -> Iterator[str]:
        if self._started:
            raise RuntimeError("A Reply can only be iterated once; read .text afterwards.")
        self._started = True
        yield from self._source(self)
        self.done = True

    @property
    def state(self) -> ConversationState:
        """Conversation state to pass to the next ``ask``."""
        return self.plan.state

    def collect(self) -> ChatResult:
        """Run to completion without streaming and return the result."""
        if not self._started:
            for _ in self:
                pass
        if not self.done:
            raise RuntimeError("The reply has not finished yet.")
        return self.result

    @property
    def result(self) -> ChatResult:
        notes = list(self.plan.notes)
        if self.llm_error is not None:
            notes.append(f"LLM unavailable ({self.llm_error.kind}): {self.llm_error.message}")
        notes.extend(f"Reply rejected by the grounding check: {issue}" for issue in self.issues)
        return ChatResult(
            response=self.text,
            products=list(self.plan.products),
            intent=self.plan.intent,
            constraints=self.plan.constraints,
            backend=self.backend,
            grounded=self.grounded,
            notes=notes,
        )


class Chatbot:
    """Retrieval plus generation for one catalog."""

    def __init__(
        self,
        catalog: pd.DataFrame,
        encoder: Encoder,
        llm: LLMClient | None = None,
        *,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> None:
        self.pipeline = Pipeline(catalog, encoder, top_k=top_k)
        self.llm = llm
        self.llm_problem: LLMError | None = None  # set by from_settings on a config error
        self._names = known_names(catalog["name"])

    @classmethod
    def from_settings(cls, catalog: pd.DataFrame, encoder: Encoder, settings: Settings) -> Chatbot:
        """Build a chatbot from settings. A bad LLM configuration degrades to templates."""
        problem: LLMError | None = None
        try:
            llm = create_llm(settings)
        except LLMError as exc:
            logger.error("LLM disabled: %s", exc.message)
            llm, problem = None, exc
        bot = cls(catalog, encoder, llm)
        bot.llm_problem = problem
        return bot

    @property
    def backend_label(self) -> str:
        return self.llm.label if self.llm else TEMPLATE_BACKEND

    def ask(
        self,
        message: str,
        state: ConversationState | None = None,
        history: Sequence[tuple[str, str]] = (),
        language: str = "auto",
    ) -> Reply:
        """Start answering ``message``. ``history`` is (role, text) pairs, oldest first."""
        plan = self.pipeline.plan(message, state)
        return Reply(
            plan,
            resolve_language(message, language),
            history,
            self.backend_label,
            self._generate,
        )

    def check_llm(self) -> None:
        """Raise ``LLMError`` if the configured LLM is unreachable or lacks its model."""
        if self.llm is not None:
            self.llm.check()

    # ------------------------------------------------------------------

    def _generate(self, reply: Reply) -> Iterator[str]:
        plan = reply.plan
        if self.llm is None or not needs_llm(plan):
            yield from self._template(reply)
            return

        parts: list[str] = []
        try:
            for chunk in self.llm.stream(build_messages(plan, reply.history, reply.language)):
                parts.append(chunk)
                yield chunk
        except LLMError as exc:
            logger.warning("LLM call failed (%s): %s", exc.kind, exc.message)
            reply.llm_error = exc
            yield from self._template(reply, already_streamed=bool(parts))
            return

        text = "".join(parts).strip()
        verdict = check_reply(text, plan, self._names)
        if verdict.ok:
            reply.text = text
            return
        logger.warning("Rejected an LLM reply: %s", "; ".join(verdict.issues))
        reply.issues = verdict.issues
        reply.grounded = False
        yield from self._template(reply, already_streamed=True)

    @staticmethod
    def _template(reply: Reply, *, already_streamed: bool = False) -> Iterator[str]:
        """Use the template reply. Yields it only if the user has not seen other text."""
        reply.backend = TEMPLATE_BACKEND
        reply.text = render(reply.plan, reply.language)
        if already_streamed:
            reply.replaced = True
        else:
            yield reply.text
