"""Follow-up handling: what carries over from one message to the next.

The first version glued earlier messages (including the assistant's own replies) onto
the new one as text, so "Apple phones" followed by "gaming laptop under 80k" became an
Apple-only laptop search. Here the carried context is the previous *structured*
constraints, and the rules decide what survives:

* The new message names a **different category**: a new topic. Nothing carries over.
* The new message names the **same category**: the user is restating the search.
  Budget-type limits (price, minimum RAM or storage) carry over unless restated;
  brand, sub-category, use cases and priorities do not.
* The new message names **no category** ("under 50k", "what about Samsung?",
  "cheaper"): a refinement. Everything carries over except what the message overrides.

Only the user's messages feed this. The assistant's replies never do.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from techbot.models import Constraints


@dataclass(frozen=True)
class ConversationState:
    """What the pipeline remembers between turns."""

    constraints: Constraints = Constraints()
    shown: frozenset[str] = frozenset()  # lowercase names already recommended


def merge_constraints(previous: Constraints, current: Constraints) -> Constraints:
    """Combine the previous search with a new message. See the module docstring."""
    if previous.is_empty:
        return current
    if current.category and previous.category and current.category != previous.category:
        return current  # a new topic

    restating = current.category is not None
    price_given = current.price_min is not None or current.price_max is not None
    wants_something = bool(current.priorities or current.use_cases or current.cheapest)

    return Constraints(
        category=current.category or previous.category,
        brand=current.brand or (None if restating else previous.brand),
        sub_category=_pick_sub_category(previous, current, restating),
        price_min=current.price_min if price_given else previous.price_min,
        price_max=current.price_max if price_given else previous.price_max,
        min_ram_gb=current.min_ram_gb or previous.min_ram_gb,
        min_storage_gb=current.min_storage_gb or previous.min_storage_gb,
        priorities=current.priorities or (() if restating else previous.priorities),
        use_cases=current.use_cases or (() if restating else previous.use_cases),
        cheapest=current.cheapest or (previous.cheapest and not (restating or wants_something)),
    )


def _pick_sub_category(previous: Constraints, current: Constraints, restating: bool) -> str | None:
    if current.sub_category:
        return current.sub_category
    if restating or current.use_cases:
        return None  # a new need replaces the old label
    return previous.sub_category


def advance(
    state: ConversationState, constraints: Constraints, shown: frozenset[str]
) -> ConversationState:
    """State after a search turn."""
    return replace(state, constraints=constraints, shown=shown)
