"""Build the processed product catalog from the raw scraped files.

Reads
    data/raw/laptops.csv       laptops from Ryans
    data/raw/phones.csv        phones from Dazzle
    data/raw/categories.xlsx   hand-labelled sub-category lists (gaming, flagship, ...)

Writes
    data/processed/products.csv         the catalog the app loads
    data/processed/cleaning_report.md   counts for every cleaning step

Usage
    pip install -e ".[data]"
    python scripts/build_dataset.py

The script exits with a non-zero status if the result fails validation, so a bad
build is never mistaken for a good one.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from techbot.catalog import CATEGORIES, normalize_catalog
from techbot.nlp.lexicon import BRANDS

logger = logging.getLogger("build_dataset")

ROOT = Path(__file__).resolve().parents[1]

# The scrapes do not contain product-level URLs, and slugs differ per shop and cannot
# be verified offline, so each row links to its shop's category page instead.
CATALOG_URLS = {
    ("ryans", "laptop"): "https://www.ryans.com/category/all-laptop",
    ("dazzle", "smartphone"): "https://dazzle.com.bd/categories/phones",
}

SUBCATEGORY_SHEETS = {
    "Gaming Phone": ("smartphone", "gaming_phone"),
    "Flagship Phone": ("smartphone", "flagship_phone"),
    "Gaming Laptop": ("laptop", "gaming_laptop"),
    "Lightweight Laptop": ("laptop", "lightweight_laptop"),
}

# The workbook's "Gaming Laptop" sheet lists only 11 high-end models, but the catalog has
# many more laptops sold as gaming machines (Victus, LOQ, TUF, ...). A name-keyword rule labels
# them too, so "gaming laptop under 100k" can find them. Disable with
# --no-heuristic-labels to use the workbook labels only.
_GAMING_NAME = re.compile(
    r"gaming|\b(?:tuf|loq|nitro|victus|legion|rog|omen|predator|alienware|aorus|katana|"
    r"cyborg|raider|stealth|vector|thunderobot|rebel|msi thin)\b",
    re.IGNORECASE,
)
_BRAND_BY_LOWER = {brand.lower(): brand for brand in BRANDS}
_CAMERA_MP = re.compile(r"(\d+)\s*MP", re.IGNORECASE)


@dataclass
class BuildReport:
    """Counts collected during the build, written to cleaning_report.md."""

    entries: dict[str, object] = field(default_factory=dict)

    def add(self, key: str, value: object) -> None:
        self.entries[key] = value

    def to_markdown(self) -> str:
        lines = ["# Data cleaning report", ""]
        lines += [f"- **{key}**: {value}" for key, value in self.entries.items()]
        return "\n".join(lines) + "\n"


def parse_camera_mp(text: object) -> int:
    """'50MP main + ultrawide' -> 50. Text with no megapixel figure -> 0."""
    if not isinstance(text, str):
        return 0
    match = _CAMERA_MP.search(text)
    return int(match.group(1)) if match else 0


def infer_brand(name: object) -> str:
    """Brand from the first word of a product name, or '' when it is not a known brand."""
    if not isinstance(name, str) or not name.strip():
        return ""
    return _BRAND_BY_LOWER.get(name.split()[0].lower(), "")


def catalog_url(shop: str, category: str) -> str:
    return CATALOG_URLS.get((shop.strip().lower(), category), "")


def load_subcategory_names(workbook: Path) -> dict[str, set[str]]:
    """Product names listed on each sub-category sheet of the workbook."""
    sheets = pd.read_excel(workbook, sheet_name=None)
    names: dict[str, set[str]] = {}
    for sheet in SUBCATEGORY_SHEETS:
        if sheet in sheets:
            names[sheet] = set(sheets[sheet]["Product Name"].astype(str).str.strip())
        else:
            logger.warning("Sheet %r not found in %s", sheet, workbook.name)
            names[sheet] = set()
    return names


def process_phones(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame["category"] = "smartphone"
    frame["camera_mp"] = frame["camera_mp"].map(parse_camera_mp)
    frame["url"] = [catalog_url(s, "smartphone") for s in frame["shop"].fillna("")]
    return frame


def process_laptops(path: Path, report: BuildReport) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame["category"] = "laptop"

    before = len(frame)
    frame = frame.drop_duplicates(
        subset=["name", "shop", "price_bdt", "processor", "ram_gb", "storage"]
    ).reset_index(drop=True)
    report.add("laptop duplicates dropped", before - len(frame))

    missing = frame["brand"].isna()
    frame.loc[missing, "brand"] = frame.loc[missing, "name"].map(infer_brand)
    report.add("laptop brands inferred from name", int(missing.sum()))
    report.add(
        "laptop brands still unknown",
        int((frame["brand"].fillna("") == "").sum()),
    )

    frame["url"] = [catalog_url(s, "laptop") for s in frame["shop"].fillna("")]
    return frame


def assign_subcategories(
    frame: pd.DataFrame, names: dict[str, set[str]], report: BuildReport
) -> pd.DataFrame:
    """Most specific label wins; the order of SUBCATEGORY_SHEETS is the priority."""
    labels = frame["category"].copy()  # default: the category itself
    for sheet, (category, label) in reversed(list(SUBCATEGORY_SHEETS.items())):
        mask = (frame["category"] == category) & frame["name"].isin(names[sheet])
        labels[mask] = label
    frame = frame.assign(sub_category=labels)

    counts = Counter(frame["sub_category"])
    for label in sorted(counts):
        report.add(f"sub_category {label}", counts[label])
    return frame


def add_heuristic_gaming_labels(frame: pd.DataFrame, report: BuildReport) -> pd.DataFrame:
    """Label unlabelled laptops as gaming when the product name says so.

    Name keywords only: a discrete GPU alone also appears on creator and workstation
    laptops, so it would mislabel some of them.
    """
    plain = (frame["category"] == "laptop") & (frame["sub_category"] == "laptop")
    added = plain & frame["name"].astype(str).str.contains(_GAMING_NAME)
    report.add("gaming laptops labelled by name keywords", int(added.sum()))
    frame = frame.copy()
    frame.loc[added, "sub_category"] = "gaming_laptop"
    return frame


def validate(frame: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    unknown = set(frame["category"]) - set(CATEGORIES)
    if unknown:
        problems.append(f"unknown categories: {sorted(unknown)}")
    if (frame["price_bdt"] <= 0).any():
        problems.append(f"{int((frame['price_bdt'] <= 0).sum())} rows with a non-positive price")
    if (frame["price_bdt"] > 1_000_000).any():
        problems.append(
            f"{int((frame['price_bdt'] > 1_000_000).sum())} rows priced above 1,000,000"
        )
    if (frame["name"] == "").any():
        problems.append("rows with an empty name")
    if (frame["storage_gb"] <= 0).any():
        problems.append(f"{int((frame['storage_gb'] <= 0).sum())} rows without parseable storage")
    return problems


def build(
    laptops: Path,
    phones: Path,
    workbook: Path,
    out: Path,
    report_path: Path,
    *,
    heuristic_labels: bool = True,
) -> int:
    report = BuildReport()
    names = load_subcategory_names(workbook)

    phone_frame = process_phones(phones)
    laptop_frame = process_laptops(laptops, report)
    merged = pd.concat([phone_frame, laptop_frame], ignore_index=True)
    merged = assign_subcategories(merged, names, report)
    if heuristic_labels:
        merged = add_heuristic_gaming_labels(merged, report)
    report.add("final gaming_laptop count", int((merged["sub_category"] == "gaming_laptop").sum()))
    catalog = normalize_catalog(merged)

    report.add("total products", len(catalog))
    report.add("phones", int((catalog["category"] == "smartphone").sum()))
    report.add("laptops", int((catalog["category"] == "laptop").sum()))
    report.add("shops", ", ".join(sorted(catalog["shop"].unique())))

    problems = validate(catalog)
    report.add("validation problems", "; ".join(problems) or "none")
    if problems:
        for problem in problems:
            logger.error("Validation failed: %s", problem)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out, index=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.to_markdown(), encoding="utf-8")
    logger.info("Wrote %d products to %s", len(catalog), out)
    logger.info("Wrote report to %s", report_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--laptops", type=Path, default=ROOT / "data/raw/laptops.csv")
    parser.add_argument("--phones", type=Path, default=ROOT / "data/raw/phones.csv")
    parser.add_argument("--workbook", type=Path, default=ROOT / "data/raw/categories.xlsx")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/products.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "data/processed/cleaning_report.md")
    parser.add_argument(
        "--no-heuristic-labels",
        action="store_true",
        help="use only the workbook's sub-category lists, without the name/GPU rules",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return build(
        args.laptops,
        args.phones,
        args.workbook,
        args.out,
        args.report,
        heuristic_labels=not args.no_heuristic_labels,
    )


if __name__ == "__main__":
    sys.exit(main())
