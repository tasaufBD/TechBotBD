"""Product facts in a form shared by the LLM prompt and the template replies.

Keeping one formatter means the prompt and the fallback always show the same numbers,
and the grounding guard can check a reply against exactly what was shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from techbot.models import Constraints, Product


def money(amount: int) -> str:
    """৳58,990. Western digits with thousands separators, the same everywhere."""
    return f"৳{amount:,}"


def storage_label(product: Product) -> str:
    """Storage as listed, with a unit added to bare phone figures ("128/256" -> "128/256GB")."""
    raw = product.storage.strip()
    if not raw:
        return ""
    return raw if re.search(r"[A-Za-z]", raw) else f"{raw}GB"


_ORDINAL = re.compile(r"^(\d+(?:st|nd|rd|th))\b")


def _generation(raw: str) -> str:
    """ "13th (Intel)" -> "13th gen". Family labels such as "Ryzen" or "Core Series 1" repeat
    what the processor name already says, so they are dropped."""
    match = _ORDINAL.match(raw.strip().lower())
    return f"{match.group(1)} gen" if match else ""


def key_specs(product: Product) -> list[str]:
    """The specs worth showing for this kind of product, in reading order."""
    specs: list[str] = []
    if product.category == "laptop":
        processor = f"{product.processor} {_generation(product.generation)}".strip()
        if processor:
            specs.append(processor)
    if product.ram_gb:
        specs.append(f"{product.ram_gb}GB RAM")
    storage = storage_label(product)
    if storage:
        specs.append(storage)
    if product.category == "laptop" and product.gpu:
        specs.append(f"{product.gpu} {product.gpu_memory}".strip())
    if product.display_inch:
        specs.append(f'{product.display_inch:g}" display')
    if product.camera_mp:
        specs.append(f"{product.camera_mp}MP camera")
    if product.battery_mah:
        specs.append(f"{product.battery_mah}mAh battery")
    return specs


def facts_line(product: Product) -> str:
    """One line: name, price, specs, shop."""
    parts = [product.name, money(product.price_bdt), *key_specs(product)]
    if product.shop:
        parts.append(f"sold by {product.shop}")
    return " | ".join(parts)


@dataclass(frozen=True)
class Shortfall:
    """How a near-miss product falls short of the stated requirements."""

    over_budget: int = 0  # taka above the price ceiling
    under_floor: int = 0  # taka below the price floor
    ram: tuple[int, int] | None = None  # (has, wanted)
    storage: tuple[int, int] | None = None  # (has, wanted)

    def __bool__(self) -> bool:
        return bool(self.over_budget or self.under_floor or self.ram or self.storage)


def shortfall(product: Product, constraints: Constraints) -> Shortfall:
    c = constraints
    over = product.price_bdt - c.price_max if c.price_max is not None else 0
    under = c.price_min - product.price_bdt if c.price_min is not None else 0
    ram = None
    if c.min_ram_gb is not None and product.ram_gb < c.min_ram_gb:
        ram = (product.ram_gb, c.min_ram_gb)
    storage = None
    if c.min_storage_gb is not None and product.storage_gb < c.min_storage_gb:
        storage = (product.storage_gb, c.min_storage_gb)
    return Shortfall(max(over, 0), max(under, 0), ram, storage)


def shortfall_text(product: Product, constraints: Constraints) -> str:
    """English description of the shortfall, for the LLM prompt."""
    gap = shortfall(product, constraints)
    parts = []
    if gap.over_budget:
        parts.append(f"{money(gap.over_budget)} above the budget")
    if gap.under_floor:
        parts.append(f"{money(gap.under_floor)} below the minimum price")
    if gap.ram:
        parts.append(f"{gap.ram[0]}GB RAM (wanted at least {gap.ram[1]}GB)")
    if gap.storage:
        parts.append(f"{gap.storage[0]}GB storage (wanted at least {gap.storage[1]}GB)")
    return "; ".join(parts)
