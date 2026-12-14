"""Intent classification and comparison parsing.

Four intents are distinguished:

* ``COMPARE``: two named products ("S25 FE vs iPhone 17e").
* ``SPEC_LOOKUP``: a question about one named product ("S25 FE battery koto?").
* ``OTHER``: a greeting, thanks or "what can you do", answered without retrieval.
* ``SEARCH``: everything else; the user wants products matching some needs.

``SPEC_LOOKUP`` is a *tentative* label. This module only sees text, so it cannot know
whether the named product exists. The pipeline resolves the product and falls back to
``SEARCH`` when it cannot.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from techbot.models import Intent
from techbot.nlp import lexicon
from techbot.nlp.extract import constraints_from_tokens, find_brands, is_model_token
from techbot.nlp.normalize import canonicalize, normalize_tokens

_VS = re.compile(r"\s+(?:vs|versus|banam|bonam|naki|বনাম|নাকি)\s+")
_BETTER_THAN = re.compile(r"^(?P<a>.+?)\s+better than\s+(?P<b>.+)$")
_OR = re.compile(r"\s+or\s+")
_PAIR_SEPARATOR = re.compile(r"\s*,\s*|\s+(?:and|with|to|&|ও|এবং|ebong)\s+")
_PUNCTUATION = re.compile(r"[?!;:()\[\]\"“”‘’।]")
_SENTENCE_DOT = re.compile(r"\.(?=\s|$)")

_COMPARE_MARKERS = frozenset(
    {
        "compare", "comparison", "comparing", "difference", "differences",
        "tulona", "tulna", "তুলনা", "তুলনামূলক", "পার্থক্য",
    }
)  # fmt: skip
_OR_CONTEXT = frozenset({"better", "which", "best", "konta", "কোনটা", "কোনটি"})

# Words that frame a comparison question but are not part of a product name.
_FILLER = frozenset(
    {
        "compare", "comparison", "comparing", "difference", "differences", "between",
        "which", "is", "are", "better", "best", "good", "the", "a", "an", "of",
        "please", "what", "whats", "tell", "me", "about", "show", "give", "than",
        "konta", "kon", "koro", "korun", "tulona", "tulna", "kemon", "ki",
        "করো", "করুন", "কোনটা", "কোনটি", "কোন", "ভালো", "ভাল", "সেরা", "তুলনা",
        "তুলনামূলক", "পার্থক্য", "এর", "দাও", "দেখাও", "বলো", "বলুন", "কি", "কী",
    }
)  # fmt: skip


def split_comparison(query: str, *, extra_brands: Iterable[str] = ()) -> tuple[str, str] | None:
    """Split a comparison question into two product fragments, or return ``None``.

    Handles "A vs B", "A better than B", "compare A and B", "difference between A and
    B" and "which is better, A or B", in English, Banglish and Bangla. Each fragment
    must look like a product (a brand, a product line or a model number), so
    "compare phones under 40k" is correctly treated as a search, not a comparison.
    The fragments are lowercase and keep the user's own spelling of the product.
    """
    brands = tuple(extra_brands)
    text = canonicalize(query)
    text = _SENTENCE_DOT.sub(" ", _PUNCTUATION.sub(" ", text))
    text = re.sub(r"[ \t]+", " ", text).strip()

    for left, right in _candidate_pairs(text):
        a, b = _clean_fragment(left), _clean_fragment(right)
        if a and b and _looks_like_product(a, brands) and _looks_like_product(b, brands):
            return a, b
    return None


def classify_intent(query: str, *, extra_brands: Iterable[str] = ()) -> Intent:
    """Classify one user message. See the module docstring for the labels."""
    brands_arg = tuple(extra_brands)
    if split_comparison(query, extra_brands=brands_arg) is not None:
        return Intent.COMPARE

    tokens = normalize_tokens(query)
    token_set = set(tokens)
    brands, _ = find_brands(tokens, brands_arg)
    constraints = constraints_from_tokens(tokens, extra_brands=brands_arg)

    has_model = any(is_model_token(t) for t in tokens)
    has_catalog_signal = (
        not constraints.is_empty
        or bool(brands)
        or has_model
        or bool(token_set & lexicon.SPEC_QUESTION_CONCEPTS)
    )
    if token_set & lexicon.SOCIAL_CONCEPTS and not has_catalog_signal:
        return Intent.OTHER

    asks_spec = bool(token_set & lexicon.SPEC_QUESTION_CONCEPTS) or {"how", "much"} <= token_set
    is_question = bool(token_set & {"how", "what", "?"})
    has_price = constraints.price_min is not None or constraints.price_max is not None
    # A model token ("a55") or a brand plus a model number ("iphone 15") pins down one
    # product even without a question word: "iphone 15 pro max price".
    names_one_product = has_model or (bool(brands) and _has_model_number(tokens))
    names_some_product = bool(brands) or has_model
    if (
        asks_spec
        and not has_price
        and not constraints.cheapest
        and "best" not in token_set
        and (names_one_product or (is_question and names_some_product))
    ):
        return Intent.SPEC_LOOKUP

    return Intent.SEARCH


def names_one_product(query: str, *, extra_brands: Iterable[str] = ()) -> bool:
    """True if the message points at a single specific product ("iphone 17 pro", "a55").

    A model token ("a55") or a brand plus a model number ("iphone 15") does; a brand or
    a category alone does not.
    """
    tokens = normalize_tokens(query)
    brands, _ = find_brands(tokens, tuple(extra_brands))
    return any(is_model_token(t) for t in tokens) or (bool(brands) and _has_model_number(tokens))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _candidate_pairs(text: str) -> list[tuple[str, str]]:
    """Possible (left, right) splits, in order of how explicit the marker is."""
    pairs: list[tuple[str, str]] = []
    padded = f" {text} "

    parts = [p for p in _VS.split(padded) if p.strip()]
    if len(parts) >= 2:
        pairs.append((parts[0], parts[1]))

    match = _BETTER_THAN.match(text)
    if match:
        pairs.append((match["a"], match["b"]))

    words = text.split()
    if _COMPARE_MARKERS & set(words):
        remaining = " ".join(w for w in words if w not in _COMPARE_MARKERS and w != "between")
        parts = [p for p in _PAIR_SEPARATOR.split(remaining) if p.strip()]
        if len(parts) >= 2:
            pairs.append((parts[0], parts[1]))

    if _OR_CONTEXT & set(words):
        parts = [p for p in _OR.split(padded) if p.strip()]
        if len(parts) >= 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def _has_model_number(tokens: list[str]) -> bool:
    """A short bare number that is not an amount or a spec ("15" in "iphone 15")."""
    for i, token in enumerate(tokens):
        if not (token.isdigit() and len(token) <= 3):
            continue
        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        if following in lexicon.MULTIPLIERS or following in lexicon.SPEC_UNITS:
            continue
        if following in lexicon.CURRENCY:
            continue
        return True
    return False


def _clean_fragment(fragment: str) -> str:
    words = [w.strip(",") for w in fragment.split()]
    return " ".join(w for w in words if w and w not in _FILLER)


def _looks_like_product(fragment: str, extra_brands: tuple[str, ...]) -> bool:
    tokens = normalize_tokens(fragment)
    brands, _ = find_brands(tokens, extra_brands)
    return bool(brands) or any(is_model_token(t) for t in tokens)
