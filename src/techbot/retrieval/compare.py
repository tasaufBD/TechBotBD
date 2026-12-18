"""Match free text to catalog products.

Used for comparisons ("S25 FE vs iPhone 17e") and spec lookups ("S25 FE battery?"),
where the user names a product and we need the exact catalog row.

Matching is token-based rather than character-based, because product names are short
and model numbers matter: "s24" must not match "S25". Tokens containing digits must
match exactly; longer plain words tolerate a typo ("galaxi").

The resolver never guesses between equally good matches. "iphone" fits several models,
so it returns ``AMBIGUOUS`` with the options and lets the caller ask the user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

import pandas as pd

from techbot.catalog import dataframe_to_products
from techbot.models import Product
from techbot.nlp import lexicon
from techbot.nlp.normalize import normalize_tokens

OK = "ok"
AMBIGUOUS = "ambiguous"
MISSING = "missing"

MIN_COVERAGE = 0.6  # share of the typed words that must appear in a product name
TIE_MARGIN = 0.02  # matches this close to the best are treated as equally good
MAX_CANDIDATES = 5
FUZZY_RATIO = 0.8

_NAME_TOKEN = re.compile(r"[a-z0-9]+")

# Words in a question that are not part of a product name: every lexicon concept except
# the product categories (which can appear in names such as "Nothing Phone"), unit
# words, and common filler.
_NOISE = (
    {word for concept in lexicon.CONCEPTS for word in concept.split()}
    - {"phone", "laptop"}
    | set(lexicon.SPEC_UNITS)
    | {"k", "in", "bd", "bangladesh", "of", "the", "is", "a", "an", "do", "does", "have",
       "has", "tell", "me", "about", "show", "give", "please", "i", "you", "it", "this",
       "that", "with", "?", "&"}
)  # fmt: skip
# Storage sizes typed without a unit ("galaxy s25 fe 256") describe a configuration, not
# the model name.
_STORAGE_SIZES = frozenset({"16", "32", "64", "128", "256", "512", "1024"})
# A fragment may say "laptop" or "phone" without the catalog name containing it.
_OPTIONAL = frozenset({"phone", "laptop"})


@dataclass(frozen=True)
class Resolution:
    status: str  # OK, AMBIGUOUS or MISSING
    product: Product | None = None  # the cheapest configuration of the matched name
    variants: tuple[Product, ...] = ()  # every configuration of that name, cheapest first
    candidates: tuple[Product, ...] = ()  # the options when ambiguous
    query: str = ""  # the cleaned text that was matched


class ProductResolver:
    """Resolves text to a product name in one catalog."""

    def __init__(self, catalog: pd.DataFrame) -> None:
        groups: dict[str, list[Product]] = {}
        for product in dataframe_to_products(catalog):
            groups.setdefault(product.name.lower(), []).append(product)
        for rows in groups.values():
            rows.sort(key=lambda p: p.price_bdt)
        self._groups = groups
        self._name_tokens = {key: frozenset(_NAME_TOKEN.findall(key)) for key in groups}
        # Words that name a brand or product line. A fragment made only of these ("dell",
        # "samsung galaxy") cannot identify one product.
        self._brand_words = (
            {str(b).lower() for b in catalog["brand"] if b}
            | {b.lower() for b in lexicon.BRANDS}
            | set(lexicon.MODEL_LINES)
        )

    def resolve(self, text: str) -> Resolution:
        """Find the product ``text`` refers to. See the module docstring."""
        tokens = _clean(text)
        if not tokens:
            return Resolution(MISSING)
        core = [t for t in tokens if t not in _OPTIONAL] or tokens
        query = " ".join(core)
        # Every typed model number must appear in the name: "a99" is not "a07".
        required = [t for t in core if any(c.isdigit() for c in t)]

        scored: list[tuple[float, float, float, str]] = []
        for key, name_tokens in self._name_tokens.items():
            if not all(t in name_tokens for t in required):
                continue
            matched = sum(1 for t in core if any(_same_token(t, n) for n in name_tokens))
            coverage = matched / len(core)
            if coverage < MIN_COVERAGE:
                continue
            explained = sum(1 for n in name_tokens if any(_same_token(t, n) for t in core))
            precision = explained / len(name_tokens)
            scored.append((0.7 * coverage + 0.3 * precision, coverage, precision, key))
        if not scored:
            return Resolution(MISSING, query=query)

        scored.sort(key=lambda s: (-s[0], s[3]))
        best_score, best_coverage, best_precision, best_key = scored[0]
        exact = best_coverage == 1.0 and best_precision == 1.0
        close = [s for s in scored if s[0] >= best_score - TIE_MARGIN]
        names_a_model = any(t not in self._brand_words for t in core)
        if exact or (len(close) == 1 and (names_a_model or len(scored) == 1)):
            rows = tuple(self._groups[best_key])
            return Resolution(OK, product=rows[0], variants=rows, query=query)

        options = tuple(self._groups[s[3]][0] for s in scored[:MAX_CANDIDATES])
        return Resolution(AMBIGUOUS, candidates=options, query=query)


def _clean(text: str) -> list[str]:
    """Normalized tokens with question words and spec amounts removed."""
    tokens = normalize_tokens(text)
    kept: list[str] = []
    for i, token in enumerate(tokens):
        if token in _NOISE:
            continue
        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        is_number = token.replace(".", "").isdigit()
        if is_number and (
            following in lexicon.MULTIPLIERS
            or following in lexicon.SPEC_UNITS
            or following in lexicon.CURRENCY
        ):
            continue  # "128 gb", "60 thousand": an amount, not part of a name
        if token in _STORAGE_SIZES:
            continue
        kept.append(token)
    return kept


def _same_token(typed: str, name_token: str) -> bool:
    if typed == name_token:
        return True
    if any(c.isdigit() for c in typed + name_token):
        return False  # model numbers must match exactly
    if len(typed) < 5 or len(name_token) < 5:
        return False
    return SequenceMatcher(None, typed, name_token).ratio() >= FUZZY_RATIO
