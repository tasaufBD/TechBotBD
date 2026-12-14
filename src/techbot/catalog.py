"""Loading, cleaning and validating product catalogs.

The catalog is a pandas DataFrame with a fixed schema (``CATALOG_COLUMNS``). Every
entry point in this module returns a frame with exactly those columns, text columns
free of NaN, and numeric columns as real numbers, so the rest of the code never has
to defend against missing values.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import pandas as pd

from techbot.models import Product

logger = logging.getLogger(__name__)

CATEGORIES = ("laptop", "smartphone")

TEXT_COLUMNS = (
    "name",
    "category",
    "sub_category",
    "brand",
    "processor",
    "generation",
    "storage",
    "gpu",
    "gpu_memory",
    "url",
    "shop",
)
INT_COLUMNS = ("price_bdt", "ram_gb", "storage_gb", "battery_mah", "camera_mp")
FLOAT_COLUMNS = ("display_inch",)

CATALOG_COLUMNS = (
    "name",
    "category",
    "sub_category",
    "brand",
    "price_bdt",
    "processor",
    "generation",
    "ram_gb",
    "storage",
    "storage_gb",
    "gpu",
    "gpu_memory",
    "display_inch",
    "battery_mah",
    "camera_mp",
    "url",
    "shop",
)

REQUIRED_COLUMNS = ("name", "category", "price_bdt")

# Columns offered in the downloadable Shop Mode template.
SHOP_TEMPLATE_COLUMNS = (
    "name",
    "category",
    "brand",
    "price_bdt",
    "processor",
    "ram_gb",
    "storage",
    "gpu",
    "display_inch",
    "battery_mah",
    "camera_mp",
    "sub_category",
    "url",
)

CATEGORY_ALIASES = {
    "laptop": "laptop",
    "laptops": "laptop",
    "notebook": "laptop",
    "smartphone": "smartphone",
    "smartphones": "smartphone",
    "phone": "smartphone",
    "phones": "smartphone",
    "mobile": "smartphone",
    "mobiles": "smartphone",
}

# Friendly column names a shop might use in its own spreadsheet.
COLUMN_ALIASES = {
    "title": "name",
    "product": "name",
    "product_name": "name",
    "price": "price_bdt",
    "price_(bdt)": "price_bdt",
    "ram": "ram_gb",
    "battery": "battery_mah",
    "camera": "camera_mp",
    "display": "display_inch",
    "screen_size": "display_inch",
}

_MISSING_BRANDS = {"", "unknown", "n/a", "na", "none", "nan"}
_STORAGE_PART = re.compile(r"(\d+(?:\.\d+)?)\s*(tb|gb)?", re.IGNORECASE)


class CatalogError(ValueError):
    """The catalog file is missing, unreadable or invalid.

    ``problems`` holds one short message per issue, suitable for showing to a user.
    """

    def __init__(self, message: str, problems: Iterable[str] = ()) -> None:
        self.problems = list(problems)
        detail = "; ".join(self.problems)
        super().__init__(f"{message}: {detail}" if detail else message)


@dataclass
class ShopUpload:
    """Result of validating a shop's CSV upload."""

    catalog: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def parse_storage_gb(value: Any) -> int:
    """Largest advertised storage size in GB.

    ``"512GB SSD"`` -> 512, ``"128/256/512/1TB"`` -> 1024 (phones list their options
    in one field, so the largest is used), ``"256GB SSD + 1TB HDD"`` -> 1280
    (laptop drives are added together).
    """
    text = "" if value is None else str(value)
    total = 0.0
    for segment in text.split("+"):
        sizes = [
            float(number) * (1024 if unit.lower() == "tb" else 1)
            for number, unit in _STORAGE_PART.findall(segment)
        ]
        if sizes:
            total += max(sizes)
    return int(round(total))


def normalize_catalog(df: pd.DataFrame, *, default_shop: str = "") -> pd.DataFrame:
    """Return ``df`` conformed to the catalog schema.

    Missing columns are added, text is stripped, numbers are coerced, categories are
    canonicalised, and ``storage_gb`` is derived from ``storage`` when absent.
    """
    frame = df.copy()

    for column in TEXT_COLUMNS:
        if column not in frame:
            frame[column] = ""
        frame[column] = _as_clean_text(frame[column])

    for column in INT_COLUMNS + FLOAT_COLUMNS:
        if column not in frame:
            frame[column] = 0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)
    for column in INT_COLUMNS:
        frame[column] = frame[column].round().astype("int64")
    for column in FLOAT_COLUMNS:
        frame[column] = frame[column].astype("float64")

    lowered = frame["category"].str.lower()
    frame["category"] = lowered.map(CATEGORY_ALIASES).fillna(lowered)

    frame.loc[frame["brand"].str.lower().isin(_MISSING_BRANDS), "brand"] = ""
    frame.loc[frame["sub_category"] == "", "sub_category"] = frame["category"]
    if default_shop:
        frame.loc[frame["shop"] == "", "shop"] = default_shop

    needs_storage = frame["storage_gb"] <= 0
    if needs_storage.any():
        parsed = frame.loc[needs_storage, "storage"].map(parse_storage_gb)
        frame.loc[needs_storage, "storage_gb"] = parsed.astype("int64")

    return frame[list(CATALOG_COLUMNS)].reset_index(drop=True)


def load_catalog(path: str | Path) -> pd.DataFrame:
    """Load the packaged product catalog and fail loudly if it is malformed."""
    path = Path(path)
    if not path.exists():
        raise CatalogError(
            f"Catalog file not found: {path}. Run `python scripts/build_dataset.py` to create it"
        )
    try:
        raw = pd.read_csv(path, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise CatalogError(f"Could not read {path.name}", [str(exc)]) from exc

    frame = normalize_catalog(raw)
    problems = _row_problems(frame)
    if problems:
        raise CatalogError(f"{path.name} contains invalid rows", problems)
    logger.info("Loaded %d products from %s", len(frame), path.name)
    return frame


def ingest_shop_csv(source: str | Path | IO[Any], shop_name: str) -> ShopUpload:
    """Validate a shop's inventory CSV for Shop Mode.

    Raises ``CatalogError`` with a list of problems the shop owner can fix. Rows with
    an unusable price or an empty name are dropped and reported as warnings.
    """
    try:
        raw = pd.read_csv(source, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise CatalogError("Could not read the file as CSV", [str(exc)]) from exc

    raw.columns = [_clean_column_name(c) for c in raw.columns]
    raw = raw.rename(columns=COLUMN_ALIASES)

    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise CatalogError(
            "Required columns are missing",
            [f"missing column: {c}" for c in missing],
        )

    categories = raw["category"].fillna("").astype(str).str.strip().str.lower()
    unknown = sorted({c for c in categories if c not in CATEGORY_ALIASES})
    if unknown:
        shown = ", ".join(repr(c) for c in unknown[:5])
        raise CatalogError(
            "Unrecognised category values",
            [f"{shown} (use 'laptop' or 'smartphone')"],
        )

    warnings: list[str] = []
    prices = pd.to_numeric(raw["price_bdt"], errors="coerce")
    names = raw["name"].fillna("").astype(str).str.strip()
    keep = (prices > 0) & (names != "")
    dropped = int((~keep).sum())
    if dropped:
        warnings.append(f"Skipped {dropped} row(s) with an empty name or a missing/zero price.")
    if not keep.any():
        raise CatalogError("No usable rows", ["every row has an empty name or invalid price"])

    catalog = normalize_catalog(raw[keep], default_shop=shop_name.strip())
    logger.info("Accepted %d shop products (%d skipped)", len(catalog), dropped)
    return ShopUpload(catalog=catalog, warnings=warnings)


def shop_template_csv() -> str:
    """A small example CSV shops can download and fill in."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(SHOP_TEMPLATE_COLUMNS)
    writer.writerow(
        ["Example Laptop 15", "laptop", "ExampleBrand", 65000, "Core i5", 16, "512GB SSD",
         "", 15.6, "", "", "", ""]
    )  # fmt: skip
    writer.writerow(
        ["Example Phone X", "smartphone", "ExampleBrand", 28000, "", 8, "128GB",
         "", 6.6, 5000, 50, "", ""]
    )  # fmt: skip
    return buffer.getvalue()


def dataframe_to_products(df: pd.DataFrame) -> list[Product]:
    """Convert catalog rows to ``Product`` objects."""
    return [Product.from_mapping(row) for row in df.to_dict("records")]


def catalog_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers for the sidebar."""
    if df.empty:
        return {"total": 0, "by_category": {}, "price_min": 0, "price_max": 0}
    return {
        "total": int(len(df)),
        "by_category": {str(k): int(v) for k, v in df["category"].value_counts().items()},
        "price_min": int(df["price_bdt"].min()),
        "price_max": int(df["price_bdt"].max()),
    }


def _as_clean_text(series: pd.Series) -> pd.Series:
    """Strip text and turn missing values into "". Safe for all-NaN float columns."""
    as_object = series.astype(object)
    return as_object.where(series.notna(), "").astype(str).str.strip()


def _clean_column_name(name: Any) -> str:
    return str(name).strip().lower().replace(" ", "_")


def _row_problems(frame: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    bad_category = frame.loc[~frame["category"].isin(CATEGORIES), "category"].unique()
    if len(bad_category):
        problems.append(f"unknown categories: {sorted(map(str, bad_category))}")
    if (frame["price_bdt"] <= 0).any():
        problems.append(f"{int((frame['price_bdt'] <= 0).sum())} row(s) with a non-positive price")
    if (frame["name"] == "").any():
        problems.append(f"{int((frame['name'] == '').sum())} row(s) with an empty name")
    return problems
