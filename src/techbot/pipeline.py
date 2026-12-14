"""One chat turn: understand the message, then find the products to talk about.

``Pipeline.plan`` is the retrieval half. It classifies the message, extracts and merges
constraints, and returns a ``TurnPlan``: the products that should ground the reply and
anything the reply must say (a clarifying question, a near miss, a note about carried
context). Producing the reply text from a plan is the generation half.

Keeping the two halves apart means everything here is deterministic and testable
without a language model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from techbot.conversation import ConversationState, advance, merge_constraints
from techbot.models import Constraints, Intent, Product
from techbot.nlp import lexicon
from techbot.nlp.extract import extract_constraints
from techbot.nlp.intent import classify_intent, names_one_product, split_comparison
from techbot.nlp.normalize import canonicalize, normalize_tokens
from techbot.retrieval.compare import AMBIGUOUS, OK, ProductResolver, Resolution
from techbot.retrieval.index import Encoder
from techbot.retrieval.ranker import Ranker, semantic_text
from techbot.settings import RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)

MAX_LOOKUP_VARIANTS = 4
_MODEL_NOT_FOUND = "The exact model you named is not in the catalog; showing similar products."

# Kinds of clarification the reply must give instead of (or before) recommending.
UNCLEAR = "unclear"  # no gadget request could be found in the message
AMBIGUOUS_PRODUCT = "ambiguous_product"  # a named product fits several catalog entries
MISSING_PRODUCT = "missing_product"  # a named product is not in the catalog


@dataclass(frozen=True)
class Clarification:
    kind: str
    subject: str = ""  # the text the user typed that could not be resolved
    options: tuple[Product, ...] = ()  # candidates, when there are several


@dataclass
class TurnPlan:
    """Everything the reply needs to know about one turn."""

    message: str
    intent: Intent
    constraints: Constraints  # the effective constraints, after merging with context
    state: ConversationState  # state to carry into the next turn
    retrieval_mode: str  # "semantic" or "lexical"
    products: list[Product] = field(default_factory=list)
    near_misses: list[Product] = field(default_factory=list)
    relaxed: tuple[str, ...] = ()  # constraints the near misses ignore
    comparison: tuple[Product, Product] | None = None
    clarification: Clarification | None = None
    notes: list[str] = field(default_factory=list)


class Pipeline:
    """Retrieval for one catalog. Build one per catalog and reuse it across turns."""

    def __init__(
        self, catalog: pd.DataFrame, encoder: Encoder, *, top_k: int = RETRIEVAL_TOP_K
    ) -> None:
        self.catalog = catalog
        self.top_k = top_k
        self.retrieval_mode = encoder.mode
        # Brands that exist in this catalog, so Shop Mode can match a shop's own brands.
        self._brands = tuple(sorted({b for b in catalog["brand"] if b}))
        self._ranker = Ranker(catalog, encoder)
        self._resolver = ProductResolver(catalog)

    def plan(self, message: str, state: ConversationState | None = None) -> TurnPlan:
        """Analyse ``message`` and retrieve what the reply should be based on."""
        state = state or ConversationState()
        text = message.strip()
        if not text:
            return self._clarify(text, state, Clarification(UNCLEAR))

        intent = classify_intent(text, extra_brands=self._brands)
        if intent is Intent.OTHER:
            return self._empty(text, Intent.OTHER, state)
        if intent is Intent.COMPARE:
            return self._plan_compare(text, state)

        notes: list[str] = []
        if intent is Intent.SPEC_LOOKUP:
            resolution = self._resolver.resolve(text)
            if resolution.status == OK:
                return self._lookup_plan(text, state, resolution)
            if resolution.status == AMBIGUOUS:
                problem = self._problem(text, resolution)
                return self._clarify(text, state, problem, intent=Intent.SPEC_LOOKUP)
            notes.append(_MODEL_NOT_FOUND)
            return self._plan_search(text, state, notes, try_lookup=False)
        return self._plan_search(text, state, notes)

    # ------------------------------------------------------------------
    # Intents
    # ------------------------------------------------------------------

    def _plan_compare(self, text: str, state: ConversationState) -> TurnPlan:
        pair = split_comparison(text, extra_brands=self._brands)
        assert pair is not None  # classify_intent only returns COMPARE when this succeeds
        left, right = (self._resolver.resolve(part) for part in pair)

        for part, resolution in zip(pair, (left, right), strict=True):
            problem = self._problem(part, resolution)
            if problem is not None:
                return self._clarify(text, state, problem, intent=Intent.COMPARE)

        assert left.product is not None and right.product is not None
        notes = [
            f"Comparing the cheapest configuration of each ({len(r.variants)} available)."
            for r in (left, right)
            if len(r.variants) > 1
        ]
        if left.product.name.lower() == right.product.name.lower():
            notes.append("Both sides resolve to the same product.")
        return TurnPlan(
            message=text,
            intent=Intent.COMPARE,
            constraints=Constraints(),
            state=state,
            retrieval_mode=self.retrieval_mode,
            products=[left.product, right.product],
            comparison=(left.product, right.product),
            notes=notes,
        )

    def _lookup_plan(self, text: str, state: ConversationState, resolution: Resolution) -> TurnPlan:
        notes = []
        if len(resolution.variants) > 1:
            notes.append(f"{len(resolution.variants)} configurations of this model are listed.")
        return TurnPlan(
            message=text,
            intent=Intent.SPEC_LOOKUP,
            constraints=Constraints(),
            state=state,
            retrieval_mode=self.retrieval_mode,
            products=list(resolution.variants[:MAX_LOOKUP_VARIANTS]),
            notes=notes,
        )

    def _plan_search(
        self,
        text: str,
        state: ConversationState,
        notes: list[str],
        *,
        try_lookup: bool = True,
    ) -> TurnPlan:
        current = extract_constraints(text, extra_brands=self._brands)
        tokens = normalize_tokens(text)
        asks_for_more = (
            bool(set(canonicalize(text).split()) & lexicon.FOLLOW_UP_TERMS)
            and not state.constraints.is_empty
        )

        # A message that is just a product name ("iphone 17 pro", "apple macbook air price")
        # is a lookup, unless it also states a budget, a ranking wish or a use case.
        pure_product_message = not (
            current.price_min
            or current.price_max
            or current.cheapest
            or current.priorities
            or current.use_cases
            or current.sub_category
            or asks_for_more
        )
        names_one = names_one_product(text, extra_brands=self._brands)
        if try_lookup and pure_product_message and (names_one or current.brand):
            resolution = self._resolver.resolve(text)
            if resolution.status == OK:
                return self._lookup_plan(text, state, resolution)
            if names_one:
                if resolution.status == AMBIGUOUS:
                    problem = self._problem(text, resolution)
                    return self._clarify(text, state, problem, intent=Intent.SPEC_LOOKUP)
                notes.append(_MODEL_NOT_FOUND)

        on_topic = not current.is_empty or bool(set(tokens) & lexicon.TOPIC_TERMS)
        if not on_topic and not asks_for_more:
            return self._clarify(text, state, Clarification(UNCLEAR))

        effective = merge_constraints(state.constraints, current)
        carried = _carried_over(current, effective)
        if carried:
            notes.append("Carried over from your previous message: " + carried + ".")

        exclude = state.shown if asks_for_more else frozenset()
        result = self._ranker.search(
            semantic_text(tokens), effective, k=self.top_k, exclude_names=exclude
        )
        notes.extend(result.notes)

        names = frozenset(p.name.lower() for p in result.products)
        new_state = advance(state, effective, (exclude | names) if asks_for_more else names)
        return TurnPlan(
            message=text,
            intent=Intent.SEARCH,
            constraints=effective,
            state=new_state,
            retrieval_mode=self.retrieval_mode,
            products=result.products,
            near_misses=result.near_misses,
            relaxed=result.relaxed,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _problem(part: str, resolution: Resolution) -> Clarification | None:
        if resolution.status == OK:
            return None
        if resolution.status == AMBIGUOUS:
            return Clarification(AMBIGUOUS_PRODUCT, subject=part, options=resolution.candidates)
        return Clarification(MISSING_PRODUCT, subject=part)

    def _empty(self, text: str, intent: Intent, state: ConversationState) -> TurnPlan:
        return TurnPlan(
            message=text,
            intent=intent,
            constraints=Constraints(),
            state=state,
            retrieval_mode=self.retrieval_mode,
        )

    def _clarify(
        self,
        text: str,
        state: ConversationState,
        clarification: Clarification | None,
        *,
        intent: Intent = Intent.SEARCH,
    ) -> TurnPlan:
        plan = self._empty(text, intent, state)
        plan.clarification = clarification
        plan.products = list(clarification.options) if clarification else []
        return plan


def _carried_over(current: Constraints, effective: Constraints) -> str:
    """Describe the constraints that came from earlier turns, for the explainability panel."""
    now, merged = current.describe(), effective.describe()
    return "; ".join(
        f"{label}: {value}" for label, value in merged.items() if now.get(label) != value
    )
