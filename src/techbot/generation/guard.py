"""Grounding guard: check an LLM reply against the data it was given.

The prompt tells the model to use only the supplied products, but instructions are not
guarantees. After generation this module verifies three things:

* every price in the reply is a price the model was given (or an obvious derivative of
  one, such as a difference between two products or the gap to the budget),
* every spec figure with a unit (16GB, 5000mAh, 50MP, 6.7 inch) belongs to one of the
  supplied products or to the user's own requirements,
* the reply does not recommend a catalog product that was not in the supplied list.

A reply that fails any check is thrown away by the caller and replaced by the
deterministic template reply, so a wrong price never reaches the user. The checks are
deliberately strict: a false alarm costs a plainer reply, a miss costs a wrong price.

Not covered: made-up product names that are not in the catalog at all, and claims
that use no numbers ("great battery life"). Those need a different kind of check.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from techbot.models import Product
from techbot.nlp.normalize import canonicalize
from techbot.pipeline import TurnPlan

MIN_REPLY_CHARS = 20
ROUNDED_TOLERANCE = 0.05  # "about ৳60,000" may stand for ৳58,990
MIN_CHECKED_PRICE = 1_000  # smaller amounts are differences or shorthand, not shelf prices

_SCALES = {
    "k": 1_000,
    "thousand": 1_000,
    "হাজার": 1_000,
    "lakh": 100_000,
    "lac": 100_000,
    "লাখ": 100_000,
}
_BENGALI_UNITS = {"জিবি": "gb", "টিবি": "tb", "মেগাপিক্সেল": "mp", "ইঞ্চি": "inch"}

_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_CURRENCY = r"(?:৳|\btk\b\.?|\bbdt\b|\btaka\b|টাকা)"
_SCALE = r"(?:\s?(?P<scale>k\b|thousand\b|lakh\b|lac\b|হাজার|লাখ))?"
_PRICE_BEFORE = re.compile(rf"{_CURRENCY}\s?(?P<n>{_NUM}){_SCALE}")
_PRICE_AFTER = re.compile(rf"(?P<n>{_NUM}){_SCALE}\s?{_CURRENCY}")
_GROUPED = re.compile(
    r"(?<![\d,.])(?P<n>\d{1,3}(?:,\d{3})+)(?![\d,])"
    r"(?!\s?(?:gb|tb|mah|mp|inch|hz|w)\b)"
)
_SPEC = re.compile(r"(?<![\w.])(?P<n>\d+(?:\.\d+)?)\s?-?\s?(?P<unit>gb|tb|mah|mp|inch(?:es)?)\b")
_STORAGE_PART = re.compile(r"(\d+(?:\.\d+)?)\s*(tb|gb)?")


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    issues: tuple[str, ...] = ()


def check_reply(text: str, plan: TurnPlan, catalog_names: Iterable[str]) -> GuardResult:
    """Verify ``text`` against ``plan``. ``catalog_names`` are lowercase product names."""
    issues: list[str] = []
    if len(text.strip()) < MIN_REPLY_CHARS:
        return GuardResult(False, ("the reply is empty or too short",))

    products = [*plan.products, *plan.near_misses]
    reply = canonicalize(text, limit=None)
    message = canonicalize(plan.message)

    allowed_prices = _allowed_prices(products, plan, message)
    for value in sorted(_prices_in(reply)):
        if value >= MIN_CHECKED_PRICE and not _price_is_grounded(value, allowed_prices):
            issues.append(f"price ৳{value:,} is not in the supplied data")

    specs = _allowed_specs(products, plan, message)
    for number, unit in sorted(_specs_in(reply)):
        if not _spec_is_grounded(number, unit, specs):
            issues.append(f"{number:g} {unit} is not a supplied spec")

    for name in _foreign_products(reply, products, message, catalog_names):
        issues.append(f"mentions '{name}', which was not in the supplied products")

    return GuardResult(not issues, tuple(issues))


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


def _prices_in(reply: str) -> set[int]:
    found: set[int] = set()
    for pattern in (_PRICE_BEFORE, _PRICE_AFTER):
        for match in pattern.finditer(reply):
            found.add(_to_amount(match["n"], match["scale"]))
    for match in _GROUPED.finditer(reply):
        found.add(_to_amount(match["n"], None))
    return found


def _to_amount(number: str, scale: str | None) -> int:
    value = float(number.replace(",", ""))
    return int(round(value * _SCALES.get(scale or "", 1)))


def _allowed_prices(products: list[Product], plan: TurnPlan, message: str) -> set[int]:
    prices = {p.price_bdt for p in products}
    bounds = {v for v in (plan.constraints.price_min, plan.constraints.price_max) if v}
    allowed = prices | bounds
    allowed.update(abs(a - b) for a, b in itertools.permutations(prices, 2))
    allowed.update(abs(price - bound) for price in prices for bound in bounds)
    # Any figure the user typed themselves is theirs to repeat.
    allowed.update(_prices_in(message))
    allowed.update(int(n.replace(",", "")) for n in re.findall(r"\d[\d,]{3,}", message))
    return allowed


def _price_is_grounded(value: int, allowed: set[int]) -> bool:
    if value in allowed:
        return True
    looks_rounded = value % 500 == 0
    return looks_rounded and any(
        abs(value - known) <= ROUNDED_TOLERANCE * known for known in allowed if known
    )


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


def _specs_in(reply: str) -> set[tuple[float, str]]:
    text = reply.replace('"', " inch ")
    for word, unit in _BENGALI_UNITS.items():
        text = text.replace(word, f" {unit} ")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 5,000 mAh -> 5000 mAh
    found = set()
    for match in _SPEC.finditer(text):
        unit = "inch" if match["unit"].startswith("inch") else match["unit"]
        found.add((float(match["n"]), unit))
    return found


def _allowed_specs(products: list[Product], plan: TurnPlan, message: str) -> dict[str, set[float]]:
    specs: dict[str, set[float]] = {k: set() for k in ("gb", "tb", "mah", "mp", "inch")}
    for p in products:
        specs["gb"].update({p.ram_gb, p.storage_gb})
        specs["mah"].add(p.battery_mah)
        specs["mp"].add(p.camera_mp)
        specs["inch"].add(p.display_inch)
        for text in (p.storage, p.gpu_memory):
            for part in text.lower().split("+"):
                for number, unit in _STORAGE_PART.findall(part):
                    value = float(number)
                    if unit == "tb":
                        specs["tb"].add(value)
                        specs["gb"].add(value * 1024)
                    else:
                        specs["gb"].add(value)
        if p.storage_gb and p.storage_gb % 1024 == 0:
            specs["tb"].add(p.storage_gb / 1024)
    c = plan.constraints
    specs["gb"].update(v for v in (c.min_ram_gb, c.min_storage_gb) if v)
    for number, unit in _specs_in(message):
        specs[unit].add(number)
    return specs


def _spec_is_grounded(number: float, unit: str, specs: dict[str, set[float]]) -> bool:
    return any(abs(number - known) < 0.051 for known in specs[unit])


# ---------------------------------------------------------------------------
# Product names
# ---------------------------------------------------------------------------


def _foreign_products(
    reply: str, products: list[Product], message: str, catalog_names: Iterable[str]
) -> list[str]:
    """Catalog products named in the reply that were neither supplied nor asked about."""
    text = f" {_words(reply)} "
    # Blank out the supplied names first, longest first, so that "iPhone 17 Pro" being
    # discussed does not look like a mention of the separate product "iPhone 17".
    supplied = sorted({_words(p.name) for p in products}, key=len, reverse=True)
    for name in supplied:
        text = re.sub(rf"(?<= ){re.escape(name)}(?= )", "", text)
    asked = f" {_words(message)} "
    foreign = []
    for name in catalog_names:
        words = _words(name)
        if words and f" {words} " in text and f" {words} " not in asked:
            foreign.append(name)
    return foreign


def _words(text: str) -> str:
    """Lowercase alphanumeric words separated by single spaces."""
    return " ".join(re.findall(r"[a-z0-9\u0980-\u09ff]+", text.lower()))


def known_names(catalog_names: Collection[str]) -> tuple[str, ...]:
    """Lowercase, de-duplicated names, ready to pass to ``check_reply``."""
    return tuple(sorted({n.lower() for n in catalog_names}))
