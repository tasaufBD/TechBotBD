"""LLM access through the OpenAI-compatible chat API.

Groq and Ollama both expose ``/chat/completions`` in the OpenAI format, so one client
covers both. The ``openai`` package is imported lazily, which keeps the rest of the
application importable (and testable) without it.

Failures are reported as ``LLMError`` with a ``kind`` and a message a user can act on.
The first version caught every exception and returned a generic apology, so when its
default Groq model was retired nobody could tell why answers had stopped working.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from typing import Any

from techbot.settings import GROQ_BASE_URL, Settings

logger = logging.getLogger(__name__)

DEPRECATIONS_URL = "https://console.groq.com/docs/deprecations"

Message = dict[str, str]


class LLMError(RuntimeError):
    """A failed or impossible LLM call.

    ``kind`` is one of: config, auth, model_not_found, rate_limit, timeout, connection,
    bad_request, server, other.
    """

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


class LLMClient:
    """Chat completions against one OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        timeout: float,
        client: Any = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self._temperature = temperature
        if client is None:
            from openai import OpenAI

            # max_retries covers rate limits, 5xx errors and dropped connections.
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self._client = client

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield the reply text as it is generated."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=list(messages),
                temperature=self._temperature,
                stream=True,
            )
            for chunk in response:
                if not chunk.choices:
                    continue
                text = getattr(chunk.choices[0].delta, "content", None)
                if text:
                    yield text
        except Exception as exc:
            raise self._translate(exc) from exc

    def complete(self, messages: Sequence[Message]) -> str:
        return "".join(self.stream(messages))

    def check(self) -> None:
        """Raise ``LLMError`` unless the endpoint is reachable and serves the model."""
        try:
            available = [m.id for m in self._client.models.list()]
        except Exception as exc:
            raise self._translate(exc) from exc
        if available and self.model not in available and f"{self.model}:latest" not in available:
            sample = ", ".join(sorted(available)[:8])
            raise LLMError(
                "model_not_found",
                f"{self.provider} does not offer the model '{self.model}'. "
                f"Available models include: {sample}.",
            )

    def _translate(self, exc: Exception) -> LLMError:
        """Turn an SDK exception into an ``LLMError`` with advice."""
        if isinstance(exc, LLMError):
            return exc
        import openai

        where = f"{self.provider} ({self.base_url})"
        if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
            return LLMError("auth", f"{where} rejected the API key. Check GROQ_API_KEY.")
        if isinstance(exc, openai.NotFoundError):
            return LLMError("model_not_found", self._model_not_found_advice())
        if isinstance(exc, openai.RateLimitError):
            return LLMError("rate_limit", f"{where} is rate limiting requests. Try again shortly.")
        # APITimeoutError subclasses APIConnectionError, so it must be checked first.
        if isinstance(exc, openai.APITimeoutError):
            return LLMError("timeout", f"{where} did not answer in time.")
        if isinstance(exc, openai.APIConnectionError):
            return LLMError("connection", self._connection_advice())
        if isinstance(exc, openai.BadRequestError):
            return LLMError("bad_request", f"{where} rejected the request: {exc.message}")
        if isinstance(exc, openai.APIStatusError):
            return LLMError("server", f"{where} returned an error (HTTP {exc.status_code}).")
        return LLMError("other", f"{type(exc).__name__}: {exc}")

    def _model_not_found_advice(self) -> str:
        if self.provider == "ollama":
            return f"Ollama has no model '{self.model}'. Run: ollama pull {self.model}"
        return (
            f"The model '{self.model}' was not found on {self.provider}. Hosted models are "
            f"retired regularly. Pick a current one (see {DEPRECATIONS_URL}) and set GROQ_MODEL."
        )

    def _connection_advice(self) -> str:
        if self.provider == "ollama":
            return f"Could not reach Ollama at {self.base_url}. Is `ollama serve` running?"
        return f"Could not reach {self.provider} at {self.base_url}. Check your network."


def create_llm(settings: Settings) -> LLMClient | None:
    """The configured client, or ``None`` for the template-only backend.

    Raises ``LLMError("config", ...)`` when the settings ask for a backend that cannot
    work, for example ``LLM_BACKEND=groq`` without ``GROQ_API_KEY``.
    """
    if settings.llm_backend == "none":
        return None
    if settings.llm_backend == "groq":
        if not settings.groq_api_key:
            raise LLMError("config", "LLM_BACKEND is 'groq' but GROQ_API_KEY is not set.")
        return LLMClient(
            provider="groq",
            base_url=GROQ_BASE_URL,
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    return LLMClient(
        provider="ollama",
        base_url=settings.ollama_base_url,
        api_key="ollama",  # Ollama ignores the key, but the SDK requires one
        model=settings.ollama_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )
