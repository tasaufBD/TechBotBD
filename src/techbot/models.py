"""Core data types shared across the package.

Everything that crosses a module boundary is one of these types, so the rest of the
code never has to pass loosely structured dicts or worry about NaN values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from typing import Any


class Intent(str, Enum):
    """What the user is trying to do with a message."""

    SEARCH = "search"  # find products matching some needs
    COMPARE = "compare"  # compare two named products
    SPEC_LOOKUP = "spec_lookup"  # ask about one named product ("S25 FE battery?")
    OTHER = "other"  # greeting, thanks, "what can you do"


class SpecPriority(str, Enum):
    """A numeric spec the user wants maximised ("best camera phone")."""

    CAMERA = "camera"
    BATTERY = "battery"
    RAM = "ram"
    DISPLAY = "display"
    STORAGE = "storage"

    @property
    def column(self) -> str:
        """Catalog column that holds this spec as a number."""
        return _PRIORITY_COLUMNS[self]


_PRIORITY_COLUMNS = {
    SpecPriority.CAMERA: "camera_mp",
    SpecPriority.BATTERY: "battery_mah",
    SpecPriority.RAM: "ram_gb",
    SpecPriority.DISPLAY: "display_inch",
    SpecPriority.STORAGE: "storage_gb",
}


@dataclass(frozen=True)
class Constraints:
    """Structured requirements extracted from a user message.

    ``category``, ``brand``, ``sub_category``, the price bounds and the minimum
    RAM/storage are hard filters. ``priorities``, ``use_cases`` and ``cheapest``
    only influence ranking.
    """

    category: str | None = None
    brand: str | None = None
    sub_category: str | None = None
    price_min: int | None = None
    price_max: int | None = None
    min_ram_gb: int | None = None
    min_storage_gb: int | None = None
    priorities: tuple[SpecPriority, ...] = ()
    use_cases: tuple[str, ...] = ()
    cheapest: bool = False

    @property
    def has_hard_filters(self) -> bool:
        return any(
            value is not None
            for value in (
                self.category,
                self.brand,
                self.sub_category,
                self.price_min,
                self.price_max,
                self.min_ram_gb,
                self.min_storage_gb,
            )
        )

    @property
    def is_empty(self) -> bool:
        return not (self.has_hard_filters or self.priorities or self.use_cases or self.cheapest)

    def describe(self) -> dict[str, str]:
        """Human-readable summary for the "how I understood your query" panel."""
        out: dict[str, str] = {}
        if self.category:
            out["Category"] = self.category
        if self.brand:
            out["Brand"] = self.brand
        if self.sub_category:
            out["Sub-category"] = self.sub_category.replace("_", " ")
        if self.price_min is not None and self.price_max is not None:
            out["Price"] = f"৳{self.price_min:,} to ৳{self.price_max:,}"
        elif self.price_max is not None:
            out["Price"] = f"up to ৳{self.price_max:,}"
        elif self.price_min is not None:
            out["Price"] = f"from ৳{self.price_min:,}"
        if self.min_ram_gb is not None:
            out["RAM"] = f"at least {self.min_ram_gb} GB"
        if self.min_storage_gb is not None:
            out["Storage"] = f"at least {self.min_storage_gb} GB"
        if self.priorities:
            out["Priority"] = ", ".join(p.value for p in self.priorities)
        if self.use_cases:
            out["Use case"] = ", ".join(self.use_cases)
        if self.cheapest:
            out["Order"] = "cheapest first"
        return out


@dataclass(frozen=True)
class Product:
    """One catalog row. Missing text is "" and missing numbers are 0."""

    name: str
    category: str
    price_bdt: int
    shop: str = ""
    sub_category: str = ""
    brand: str = ""
    processor: str = ""
    generation: str = ""
    ram_gb: int = 0
    storage: str = ""
    storage_gb: int = 0
    gpu: str = ""
    gpu_memory: str = ""
    display_inch: float = 0.0
    battery_mah: int = 0
    camera_mp: int = 0
    url: str = ""
    score: float | None = None  # similarity score, set by the retriever

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> Product:
        """Build a product from a DataFrame row or dict, tolerating NaN and strings."""
        values: dict[str, Any] = {}
        for f in fields(cls):
            if f.name == "score" or f.name not in row:
                continue
            raw = row[f.name]
            if f.type in ("int", int):
                values[f.name] = _to_int(raw)
            elif f.type in ("float", float):
                values[f.name] = _to_float(raw)
            else:
                values[f.name] = _to_text(raw)
        return cls(**values)

    def with_score(self, score: float) -> Product:
        return replace(self, score=float(score))

    def spec(self, priority: SpecPriority) -> float:
        """Numeric value of one ranking spec."""
        return float(getattr(self, priority.column))


@dataclass
class ChatResult:
    """What the pipeline returns for one user message."""

    response: str
    products: list[Product]
    intent: Intent
    constraints: Constraints
    backend: str = "none"
    grounded: bool = True  # False when the guard replaced the LLM reply
    notes: list[str] = field(default_factory=list)  # for the explainability panel


def _to_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _to_int(value: Any) -> int:
    number = _to_float(value)
    return int(round(number))


def _to_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(number) else number
