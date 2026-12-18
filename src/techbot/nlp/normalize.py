"""Query normalization.

``normalize_tokens`` turns noisy Bangla, Banglish or English text into a list of
canonical tokens that the extractors and the embedding model can work with:

1. Unicode cleanup: truncate to 1000 characters, NFKC, lowercase, Bengali digits to
   ASCII, zero-width characters removed (not replaced by a space, which would split a
   word in two).
2. Tokenization: Bengali words, ASCII words and numbers become separate tokens, with
   units split off numbers (``60k`` -> ``60``, ``k``).
3. Lexicon mapping: Bengali and Banglish words are replaced by their English concept
   (``ল্যাপটপ`` -> ``laptop``, ``moddhe`` -> ``under``). Unknown words pass through.

Product names are left alone, so ``iPhone 15 Pro Max`` stays intact.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from techbot.nlp import lexicon

_ZERO_WIDTH = {ord(c): None for c in "\u200b\u200c\u200d\u2060\ufeff"}
_BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# "50k-80k" -> "50k to 80k". The left side must start a number so that CPU names such
# as "i5-1235u" are untouched.
_RANGE_DASH = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?[a-z]{0,6})\s*[-–—~]\s*(?=\d)")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
_TOKEN = re.compile(r"\d+(?:\.\d+)?[a-z0-9]*|[a-z][a-z0-9]*|[\u0980-\u09ff]+|[&?]")
_NUMBER_UNIT = re.compile(r"^(\d+(?:\.\d+)?)([a-z]+)$")
_BENGALI_CHAR = re.compile(r"[\u0980-\u09ff]")

_MIN_STEM = 3  # shortest Bengali stem allowed to match an inflected word
MAX_QUERY_CHARS = 1000  # longer input is truncated; real queries are far shorter


def canonicalize(text: str, *, limit: int | None = MAX_QUERY_CHARS) -> str:
    """Unicode-level cleanup shared by every text-processing step.

    ``limit`` truncates user input; pass ``None`` for text that is not user input, such
    as a generated reply.
    """
    text = unicodedata.normalize("NFKC", text if limit is None else text[:limit])
    text = text.translate(_ZERO_WIDTH).translate(_BENGALI_DIGITS).lower()
    return text


def split_tokens(text: str) -> list[str]:
    """Tokenize canonical text. Does not apply the lexicon."""
    text = _RANGE_DASH.sub(r"\1 to ", text)
    text = _DIGIT_COMMA.sub("", text)
    tokens: list[str] = []
    for token in _TOKEN.findall(text):
        match = _NUMBER_UNIT.match(token)
        if match and match.group(2) in lexicon.SPLIT_UNITS:
            tokens.extend(match.groups())
        else:
            tokens.append(token)
    return tokens


def _build_variants() -> dict[tuple[str, ...], str]:
    """Lookup table: token tuple of a spelling -> canonical replacement."""
    table: dict[tuple[str, ...], str] = {}

    def add(spelling: str, canonical: str) -> None:
        key = tuple(split_tokens(canonicalize(spelling)))
        if key:
            table[key] = canonical

    for canonical, spellings in lexicon.CONCEPTS.items():
        for spelling in spellings:
            add(spelling, canonical)
    for spelling in lexicon.DROPPED:
        add(spelling, "")
    for canonical, spellings in lexicon.BENGALI_BRAND_SPELLINGS.items():
        for spelling in spellings:
            add(spelling, canonical)
    return table


_VARIANTS = _build_variants()
_MAX_PHRASE = max(len(key) for key in _VARIANTS)
_SUFFIXES = sorted(
    {unicodedata.normalize("NFKC", s).translate(_ZERO_WIDTH) for s in lexicon.BENGALI_SUFFIXES},
    key=len,
    reverse=True,
)


def _lookup(chunk: tuple[str, ...]) -> str | None:
    """Replacement for a run of tokens, allowing an inflected Bengali last word."""
    hit = _VARIANTS.get(chunk)
    if hit is not None:
        return hit
    last = chunk[-1]
    if not _BENGALI_CHAR.search(last):
        return None
    for suffix in _SUFFIXES:
        if last.endswith(suffix):
            stem = last[: -len(suffix)]
            if len(stem) >= _MIN_STEM:
                hit = _VARIANTS.get(chunk[:-1] + (stem,))
                if hit is not None:
                    return hit
    return None


@lru_cache(maxsize=2048)
def _normalize_tokens(text: str) -> tuple[str, ...]:
    tokens = split_tokens(canonicalize(text))
    out: list[str] = []
    i = 0
    while i < len(tokens):
        for length in range(min(_MAX_PHRASE, len(tokens) - i), 0, -1):
            replacement = _lookup(tuple(tokens[i : i + length]))
            if replacement is not None:
                out.extend(replacement.split())
                i += length
                break
        else:
            out.append(tokens[i])
            i += 1
    return tuple(out)


def normalize_tokens(text: str) -> list[str]:
    """Canonical tokens for ``text``. See the module docstring."""
    return list(_normalize_tokens(text))


def normalize(text: str) -> str:
    """Canonical tokens joined by single spaces. Used as the embedding query."""
    return " ".join(_normalize_tokens(text))
