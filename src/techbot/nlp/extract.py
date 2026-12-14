"""Turn a user message into structured ``Constraints``.

Everything here works on the normalized token list from ``normalize.py``, so one set
of rules covers Bangla, Banglish and English. The rules are deliberately conservative:
a number is only read as a price when the surrounding words support it, because the
cost of inventing a filter ("under ৳5,000" for "5000mAh") is a wrong, empty answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from techbot.models import Constraints, SpecPriority
from techbot.nlp import lexicon
from techbot.nlp.normalize import normalize_tokens

_NUM = r"\d{1,9}(?:\.\d{1,3})?"  # bounded: a 500-digit paste must not overflow float()
_NUMBER = re.compile(rf"^{_NUM}$")
_CUES = lexicon.CEILING_CUES | lexicon.FLOOR_CUES | lexicon.APPROX_CUES
_CUE_RADIUS = 2

_UNITS = "|".join(sorted(lexicon.SPEC_UNITS))
_MULT = "k|thousand|lakh"
_RANGE = re.compile(
    rf"(?P<between>\bbetween )?(?<![\d.])(?P<a>{_NUM})(?: (?P<ua>{_MULT}))?(?: tk)? "
    rf"(?P<sep>to|and) (?P<b>{_NUM})(?: (?P<ub>{_MULT}))?(?: tk)?"
    rf"(?P<tail> under)?(?! (?:{_UNITS})\b)(?![\d.])"
)
# "ram 64 gb storage" must not count as 64 GB of RAM, hence the lookahead.
_RAM = re.compile(
    r"\b(\d{1,3}) gb ram\b"
    r"|\bram (\d{1,3})(?: gb)?(?! (?:gb )?(?:ssd|hdd|storage|rom|nvme))\b"
)
# RAM is never measured in terabytes and is rarely 128 GB or more, so an unlabelled
# "1tb" or "256 gb" can only be storage. An unlabelled "16 gb" stays ambiguous.
_UNLABELLED_STORAGE = re.compile(rf"\b({_NUM}) (tb|gb)\b(?! (?:ram|memory))")
_STORAGE = re.compile(
    rf"\b({_NUM}) (gb|tb) (?:ssd|hdd|storage|rom|nvme)\b"
    rf"|\b(?:storage|ssd|rom|nvme) ({_NUM}) (gb|tb)\b"
)

# Alphanumeric tokens that are specs, not product models: CPUs (i5, r7), GPUs (rtx4060),
# memory and connectivity standards (ddr5, wifi6).
_SPEC_TOKEN = re.compile(r"^(?:[ir][3579]|(?:rtx|gtx|rx|gt|mx)\d+|(?:lp)?ddr\d|wifi\d|usb\d)$")
# Suffixes that make "<number><suffix>" a unit or CPU/GPU/resolution tag ("13th", "1080p",
# "13700h", "4060ti"), not a model such as "17e" or "2a".
_NON_MODEL_SUFFIXES = frozenset(
    {
        "gb", "tb", "mb", "k", "g", "hz", "mhz", "w", "wh", "th", "st", "nd", "rd", "mp",
        "mah", "gen", "inch", "fps", "p", "h", "u", "hs", "hx", "ti",
    }
)  # fmt: skip


@dataclass(frozen=True)
class _Amount:
    """A price-like number found in the query."""

    start: int  # index of the number token
    end: int  # index after the last token it consumed (multiplier, currency)
    value: int
    direction: str | None  # "max", "min", "around" or None when no cue was found


def extract_constraints(query: str, *, extra_brands: Iterable[str] = ()) -> Constraints:
    """Extract constraints from a raw user message."""
    return constraints_from_tokens(normalize_tokens(query), extra_brands=extra_brands)


def constraints_from_tokens(
    tokens: Sequence[str], *, extra_brands: Iterable[str] = ()
) -> Constraints:
    """Extract constraints from tokens already produced by ``normalize_tokens``."""
    text = " ".join(tokens)

    brands, implied_categories = find_brands(tokens, extra_brands)
    brand = brands[0] if len(brands) == 1 else None
    category = _category(tokens, implied_categories)

    use_cases = _present(tokens, lexicon.USE_CASE_CONCEPTS)
    sub_category = None
    if "gaming" in use_cases and category == "laptop":
        sub_category = "gaming_laptop"
    elif "gaming" in use_cases and category == "smartphone":
        sub_category = "gaming_phone"
    elif "lightweight" in use_cases and category in (None, "laptop"):
        category, sub_category = "laptop", "lightweight_laptop"
    elif "flagship" in use_cases and category in (None, "smartphone"):
        category, sub_category = "smartphone", "flagship_phone"

    price_min, price_max = _extract_price(tokens, text)
    min_ram = _extract_min_ram(text)
    min_storage = _extract_min_storage(text)

    priorities = [SpecPriority(name) for name in _present(tokens, lexicon.PRIORITY_CONCEPTS)]
    # "16GB RAM" states a requirement, so it is a filter, not a ranking priority.
    if min_ram is not None:
        priorities = [p for p in priorities if p is not SpecPriority.RAM]
    if min_storage is not None:
        priorities = [p for p in priorities if p is not SpecPriority.STORAGE]

    return Constraints(
        category=category,
        brand=brand,
        sub_category=sub_category,
        price_min=price_min,
        price_max=price_max,
        min_ram_gb=min_ram,
        min_storage_gb=min_storage,
        priorities=tuple(priorities),
        use_cases=tuple(use_cases),
        cheapest="cheap" in tokens,
    )


# ---------------------------------------------------------------------------
# Brand and category
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _brand_index(extra: tuple[str, ...]) -> dict[str, str]:
    index = {brand.lower(): brand for brand in lexicon.BRANDS}
    for brand in extra:
        clean = brand.strip()
        # Multi-word brands are not supported; they would need phrase matching.
        if clean and " " not in clean and clean.lower() not in index:
            index[clean.lower()] = clean
    return index


def find_brands(
    tokens: Sequence[str], extra_brands: Iterable[str] = ()
) -> tuple[list[str], list[str]]:
    """Brands mentioned in ``tokens`` and the categories their product lines imply.

    ``extra_brands`` lets Shop Mode recognise brands that only exist in the uploaded
    catalog. Both lists keep first-seen order and contain no duplicates.
    """
    index = _brand_index(tuple(sorted(set(extra_brands))))
    brands: list[str] = []
    categories: list[str] = []

    for i, token in enumerate(tokens):
        brand = index.get(token)
        if brand is not None:
            if token in lexicon.AMBIGUOUS_BRANDS and not _confirms_brand(tokens, i):
                continue
            _add_unique(brands, brand)
            continue
        alias = _model_line(token)
        if alias is not None:
            line_brand, line_category = lexicon.MODEL_LINES[alias]
            _add_unique(brands, line_brand)
            if line_category:
                _add_unique(categories, line_category)
    return brands, categories


def is_model_token(token: str) -> bool:
    """True for tokens that look like a product model ("s25", "17e", "a55")."""
    if not (any(c.isdigit() for c in token) and any(c.isalpha() for c in token)):
        return False
    if _SPEC_TOKEN.match(token):
        return False
    match = re.match(r"^\d+(?:\.\d+)?([a-z]+)$", token)
    return not (match and match.group(1) in _NON_MODEL_SUFFIXES)


def _model_line(token: str) -> str | None:
    for alias in lexicon.MODEL_LINES:
        if token in (alias, alias + "s"):
            return alias
        if token.startswith(alias) and token[len(alias) :].isdigit():
            return alias
    return None


def _confirms_brand(tokens: Sequence[str], index: int) -> bool:
    following = tokens[index + 1] if index + 1 < len(tokens) else ""
    return following in lexicon.AMBIGUOUS_BRAND_FOLLOWERS or following[:1].isdigit()


def _category(tokens: Sequence[str], implied: Sequence[str]) -> str | None:
    found: list[str] = []
    for token in tokens:
        if token == "phone":
            _add_unique(found, "smartphone")
        elif token == "laptop":
            _add_unique(found, "laptop")
    for category in implied:
        _add_unique(found, category)
    # Two different categories ("laptop or phone") means the user has not chosen one.
    return found[0] if len(found) == 1 else None


# ---------------------------------------------------------------------------
# Price
# ---------------------------------------------------------------------------


def _extract_price(tokens: Sequence[str], text: str) -> tuple[int | None, int | None]:
    explicit_range = _find_range(text)
    if explicit_range is not None:
        return explicit_range

    ceilings: list[int] = []
    floors: list[int] = []
    around: list[int] = []
    for amount in _find_amounts(tokens):
        if amount.direction == "min":
            floors.append(amount.value)
        elif amount.direction == "around":
            around.append(amount.value)
        else:  # "max", or no cue at all: a lone budget figure is read as a ceiling
            ceilings.append(amount.value)

    price_max = min(ceilings) if ceilings else None
    price_min = max(floors) if floors else None
    if around and price_max is None and price_min is None:
        centre = around[0]
        spread = lexicon.APPROX_SPREAD
        price_min = int(round(centre * (1 - spread), -2))
        price_max = int(round(centre * (1 + spread), -2))
    if price_min is not None and price_max is not None and price_min > price_max:
        price_min = None  # contradictory bounds: keep the ceiling
    return price_min, price_max


def _find_range(text: str) -> tuple[int, int] | None:
    """Detect "50k to 80k", "between 50k and 80k" and "50 thousand and 80 thousand under"."""
    for match in _RANGE.finditer(text):
        if match["sep"] == "and" and not (match["between"] or match["tail"]):
            continue  # "8 and 16" is not a price range without "between" or a cue
        mult_a = lexicon.MULTIPLIERS.get(match["ua"] or "")
        mult_b = lexicon.MULTIPLIERS.get(match["ub"] or "")
        # "50 to 80 thousand": the unit on the second number applies to both.
        mult_a = mult_a or mult_b or 1
        mult_b = mult_b or (mult_a if match["ua"] is None else 1)
        low = round(float(match["a"]) * mult_a)
        high = round(float(match["b"]) * mult_b)
        low, high = sorted((low, high))
        if low >= lexicon.MIN_PRICE and high <= lexicon.MAX_PRICE:
            return int(low), int(high)
    return None


def _find_amounts(tokens: Sequence[str]) -> list[_Amount]:
    amounts: list[_Amount] = []
    claimed_cues: set[int] = set()
    n = len(tokens)

    for i, token in enumerate(tokens):
        if not _NUMBER.match(token):
            continue
        previous = tokens[i - 1] if i else ""
        if previous in lexicon.MODEL_NUMBER_PREFIXES:
            continue  # "rtx 4060", "inspiron 3520"
        following = tokens[i + 1] if i + 1 < n else ""
        if following in lexicon.SPEC_UNITS:
            continue  # "16 gb", "5000 mah"

        end = i + 1
        multiplier = 1
        if following in lexicon.MULTIPLIERS:
            multiplier = lexicon.MULTIPLIERS[following]
            end += 1
        value = int(round(float(token) * multiplier))
        has_currency = previous in lexicon.CURRENCY or (end < n and tokens[end] in lexicon.CURRENCY)
        if has_currency and end < n and tokens[end] in lexicon.CURRENCY:
            end += 1

        cue_index = _nearest_cue(tokens, i, end, claimed_cues)
        explicit = multiplier != 1 or has_currency
        if not explicit and cue_index is None and value < lexicon.BARE_NUMBER_MIN:
            continue  # "2024 model", "inspiron 3520": too small to be a price on its own
        if not lexicon.MIN_PRICE <= value <= lexicon.MAX_PRICE:
            continue

        direction = None
        if cue_index is not None:
            claimed_cues.add(cue_index)
            direction = _cue_direction(tokens[cue_index])
        amounts.append(_Amount(start=i, end=end, value=value, direction=direction))
    return amounts


def _nearest_cue(tokens: Sequence[str], start: int, end: int, claimed: set[int]) -> int | None:
    """Closest unclaimed cue word within a few tokens of the number.

    English puts the cue before the number ("under 60k") and Bangla after it
    ("৬০ হাজারের মধ্যে"). Claiming each cue for one number keeps "above 40k under 60k"
    and its Bangla word order from attaching both cues to the same amount.
    """
    candidates: list[tuple[int, int, int]] = []  # (distance, side, index)
    low, high = max(0, start - _CUE_RADIUS), min(len(tokens), end + _CUE_RADIUS)
    for index in range(low, high):
        if start <= index < end or index in claimed or tokens[index] not in _CUES:
            continue
        if index < start:
            candidates.append((start - index, 0, index))
        else:
            candidates.append((index - (end - 1), 1, index))
    # Nearest wins; on a tie the left side (side 0, the English order) wins.
    return min(candidates)[2] if candidates else None


def _cue_direction(cue: str) -> str:
    if cue in lexicon.FLOOR_CUES:
        return "min"
    if cue in lexicon.APPROX_CUES:
        return "around"
    return "max"


# ---------------------------------------------------------------------------
# RAM and storage minimums
# ---------------------------------------------------------------------------


def _extract_min_ram(text: str) -> int | None:
    """Only a labelled amount counts: "16 gb ram" or "ram 16". A bare "16gb" is ambiguous."""
    values = [int(m[1] or m[2]) for m in _RAM.finditer(text)]
    values = [v for v in values if 1 <= v <= 128]
    return max(values) if values else None


def _extract_min_storage(text: str) -> int | None:
    values: list[int] = []
    for match in _STORAGE.finditer(text):
        number = float(match[1] or match[3])
        unit = match[2] or match[4]
        values.append(int(round(number * (1024 if unit == "tb" else 1))))
    for match in _UNLABELLED_STORAGE.finditer(text):
        number = float(match[1])
        if match[2] == "tb" or number >= 128:
            values.append(int(round(number * (1024 if match[2] == "tb" else 1))))
    values = [v for v in values if 16 <= v <= 16_384]
    return max(values) if values else None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _present(tokens: Sequence[str], vocabulary: Iterable[str]) -> list[str]:
    """Members of ``vocabulary`` found in ``tokens``, in order of first appearance."""
    wanted = set(vocabulary)
    found: list[str] = []
    for token in tokens:
        if token in wanted:
            _add_unique(found, token)
    return found


def _add_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)
