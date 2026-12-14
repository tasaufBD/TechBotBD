"""Hybrid retrieval: exact filters first, then a blended ranking of what is left.

Why filters come first: embeddings are soft. For "laptop under 60k" the most similar
laptops are often premium ones, and filtering *after* a top-k search can leave nothing.
So constraints the user stated precisely (category, brand, price, minimum RAM or
storage) are applied exactly with pandas, and the embedding model only orders the
survivors.

Ranking blends several signals into one 0..1 score. Each signal is first made
comparable by converting it to a rank within the candidate set:

* semantic similarity of the query to the product text (always),
* the spec the user asked to maximise, such as camera or battery,
* cheapness, when the user asked for "cheap" or "cheapest",
* closeness to the budget ceiling, when only a ceiling was given ("the best you can
  get for 60k" tends to mean a pricier model, not the cheapest one),
* a bonus for products carrying the requested sub-category label.

The weights are heuristics, not learned values. They are constants at the top of this
module so they can be tuned against the evaluation set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from techbot.models import Constraints, Product
from techbot.nlp import lexicon
from techbot.retrieval.index import Encoder, VectorIndex
from techbot.settings import RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)

W_SEMANTIC = 0.4
W_SPEC = 0.6
W_CHEAP = 0.6
W_BUDGET = 0.25
W_SUBCATEGORY = 1.0  # larger than the rest combined: labelled products always rank first
NEAR_MISS_COUNT = 3

_CATEGORY_WORDS = {"laptop": "laptop notebook", "smartphone": "smartphone mobile phone"}
_PRICE_WORDS = lexicon.CEILING_CUES | lexicon.FLOOR_CUES | lexicon.APPROX_CUES | {
    "to", "and", "between", "tk", "k", "thousand", "lakh",
}  # fmt: skip


@dataclass
class SearchResult:
    products: list[Product]
    near_misses: list[Product] = field(default_factory=list)
    relaxed: tuple[str, ...] = ()  # which constraints the near misses ignore
    notes: list[str] = field(default_factory=list)  # for the explainability panel


def product_text(row: dict) -> str:
    """The text that represents a product in the embedding space."""
    parts = [str(row["name"])]
    if row["brand"]:
        parts.append(str(row["brand"]))
    parts.append(_CATEGORY_WORDS.get(row["category"], row["category"]))
    if row["sub_category"] and row["sub_category"] != row["category"]:
        parts.append(row["sub_category"].replace("_", " "))
    spec = []
    if row["processor"]:
        spec.append(f"{row['processor']} {row['generation']}".strip() + " processor")
    if row["ram_gb"]:
        spec.append(f"{row['ram_gb']}GB RAM")
    if row["storage"]:
        spec.append(f"{row['storage']} storage")
    if row["gpu"]:
        spec.append(f"{row['gpu']} {row['gpu_memory']}".strip() + " graphics")
    if row["display_inch"]:
        spec.append(f"{row['display_inch']:g} inch display")
    if row["battery_mah"]:
        spec.append(f"{row['battery_mah']}mAh battery")
    if row["camera_mp"]:
        spec.append(f"{row['camera_mp']}MP camera")
    return ". ".join([" ".join(parts), *spec])


def semantic_text(tokens: list[str]) -> str:
    """Query text for the embedding model: the message minus its price expressions.

    Budget words and amounts are handled by exact filters, so leaving them in only adds
    noise ("60", "thousand", "under") to the embedding.
    """
    kept: list[str] = []
    for i, token in enumerate(tokens):
        if token in _PRICE_WORDS:
            continue
        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        if token.replace(".", "").isdigit() and (
            following in lexicon.MULTIPLIERS
            or following in lexicon.CURRENCY
            or len(token) >= 5  # a bare 5+ digit number is a price, not a model name
        ):
            continue
        kept.append(token)
    return " ".join(kept)


class Ranker:
    """Filters and ranks a catalog for one query."""

    def __init__(self, catalog: pd.DataFrame, encoder: Encoder) -> None:
        self._df = catalog.reset_index(drop=True)
        self._records = self._df.to_dict("records")
        self._encoder = encoder
        vectors = encoder.encode_passages([product_text(r) for r in self._records])
        self._index = VectorIndex(vectors)
        logger.info(
            "Indexed %d products (%s encoder, %s index)",
            len(self._df),
            encoder.mode,
            self._index.backend,
        )

    @property
    def index_backend(self) -> str:
        return self._index.backend

    def search(
        self,
        query: str,
        constraints: Constraints,
        *,
        k: int = RETRIEVAL_TOP_K,
        exclude_names: frozenset[str] = frozenset(),
    ) -> SearchResult:
        """Best ``k`` products for ``query`` under ``constraints``."""
        df = self._df
        notes: list[str] = []

        mask = _hard_mask(df, constraints)
        if exclude_names:
            mask &= ~df["name"].str.lower().isin(exclude_names)
        candidates = np.flatnonzero(mask.to_numpy())
        if candidates.size == 0:
            return self._no_match(constraints, exclude_names)

        labelled = None
        if constraints.sub_category:
            labelled = np.flatnonzero(
                (mask & (df["sub_category"] == constraints.sub_category)).to_numpy()
            )
            label = constraints.sub_category.replace("_", " ")
            if labelled.size == 0:
                # Nothing carries the label within these filters. Saying so, and showing
                # labelled products that miss another filter by a little, beats padding
                # the answer with products that are not what was asked for.
                miss = self._no_match(constraints, exclude_names, hard_label=True)
                if miss.near_misses:
                    return miss
                notes.append(f"No product labelled '{label}' matches the other filters.")
            elif labelled.size >= k:
                candidates, labelled = labelled, None  # enough exact label matches

        scores = self._score(query, constraints, candidates, labelled, notes)
        prices = df["price_bdt"].to_numpy()[candidates]
        order = np.lexsort((prices, -scores))  # best score first, cheaper wins ties

        products: list[Product] = []
        seen: set[str] = set()
        for position in order:
            row = self._records[int(candidates[position])]
            key = row["name"].lower()
            if key in seen:
                continue
            seen.add(key)
            products.append(Product.from_mapping(row).with_score(float(scores[position])))
            if len(products) == k:
                break

        if labelled is not None and labelled.size and constraints.sub_category:
            wanted = constraints.sub_category
            unlabelled = [p for p in products if p.sub_category != wanted]
            if unlabelled:
                label = wanted.replace("_", " ")
                notes.append(
                    f"Only {len(products) - len(unlabelled)} product(s) carry the '{label}' "
                    "label; the rest are the closest matches by description."
                )
        return SearchResult(products=products, notes=notes)

    # ------------------------------------------------------------------

    def _score(
        self,
        query: str,
        constraints: Constraints,
        candidates: np.ndarray,
        labelled: np.ndarray | None,
        notes: list[str],
    ) -> np.ndarray:
        df = self._df
        query_vector = self._encoder.encode_queries([query or "gadget"])[0]
        semantic = _spread(self._index.scores(query_vector, candidates))
        parts: list[tuple[float, np.ndarray]] = [(W_SEMANTIC, semantic)]

        spec_rank = self._spec_rank(constraints, candidates, notes)
        if spec_rank is not None:
            parts.append((W_SPEC, spec_rank))

        price_rank = _percentile(df["price_bdt"].to_numpy()[candidates])
        if constraints.cheapest:
            parts.append((W_CHEAP, 1.0 - price_rank))
        elif constraints.price_max is not None and spec_rank is None:
            parts.append((W_BUDGET, price_rank))

        if labelled is not None and labelled.size:
            bonus = np.isin(candidates, labelled).astype(float)
            parts.append((W_SUBCATEGORY, bonus))

        total = sum(weight for weight, _ in parts)
        return sum(weight * values for weight, values in parts) / total

    def _spec_rank(
        self, constraints: Constraints, candidates: np.ndarray, notes: list[str]
    ) -> np.ndarray | None:
        """Mean percentile rank over the requested specs, or None if none are usable."""
        ranks: list[np.ndarray] = []
        for priority in constraints.priorities:
            values = self._df[priority.column].to_numpy()[candidates]
            if not np.any(values > 0):
                notes.append(
                    f"The catalog has no '{priority.value}' data for these products, "
                    "so that priority was ignored."
                )
                continue
            ranks.append(_percentile(values))
        return np.mean(ranks, axis=0) if ranks else None

    def _no_match(
        self,
        constraints: Constraints,
        exclude_names: frozenset[str],
        *,
        hard_label: bool = False,
    ) -> SearchResult:
        """Nothing satisfies every filter: find the closest products that miss by a little.

        With ``hard_label`` the sub-category label stays a requirement, so only labelled
        products are offered, for example gaming laptops above the stated budget.
        """
        df = self._df
        has_price = constraints.price_min is not None or constraints.price_max is not None
        has_specs = constraints.min_ram_gb is not None or constraints.min_storage_gb is not None
        attempts: list[tuple[str, bool, bool]] = []
        if has_price:
            attempts.append(("price", True, False))
        if has_specs:
            attempts.append(("RAM/storage", False, True))
        if has_price and has_specs:
            attempts.append(("price and RAM/storage", True, True))

        for label, skip_price, skip_specs in attempts:
            mask = _hard_mask(df, constraints, skip_price=skip_price, skip_specs=skip_specs)
            if hard_label:
                mask &= df["sub_category"] == constraints.sub_category
            if exclude_names:
                mask &= ~df["name"].str.lower().isin(exclude_names)
            if not mask.any():
                continue
            rows = df[mask].copy()
            rows["_miss"] = _shortfall(rows, constraints)
            rows = rows.sort_values(["_miss", "price_bdt"]).drop_duplicates("name")
            picked = rows.head(NEAR_MISS_COUNT).index
            near = [Product.from_mapping(self._records[i]) for i in picked]
            subject = "labelled products" if hard_label else "products"
            return SearchResult(
                products=[],
                near_misses=near,
                relaxed=tuple(label.split(" and ")),
                notes=[f"Nothing matched every filter. Closest {subject} ignore: {label}."],
            )
        return SearchResult(products=[], notes=["Nothing matched the filters."])


def _hard_mask(
    df: pd.DataFrame,
    c: Constraints,
    *,
    skip_price: bool = False,
    skip_specs: bool = False,
) -> pd.Series:
    """Rows satisfying every hard filter. The sub-category label is handled separately."""
    mask = pd.Series(True, index=df.index)
    if c.category:
        mask &= df["category"] == c.category
    if c.brand:
        mask &= df["brand"].str.lower() == c.brand.lower()
    if not skip_price:
        if c.price_max is not None:
            mask &= df["price_bdt"] <= c.price_max
        if c.price_min is not None:
            mask &= df["price_bdt"] >= c.price_min
    if not skip_specs:
        if c.min_ram_gb is not None:
            mask &= df["ram_gb"] >= c.min_ram_gb
        if c.min_storage_gb is not None:
            mask &= df["storage_gb"] >= c.min_storage_gb
    return mask


def _shortfall(rows: pd.DataFrame, c: Constraints) -> np.ndarray:
    """How far each row misses the stated requirements, as a relative amount."""
    miss = np.zeros(len(rows))
    price = rows["price_bdt"].to_numpy(dtype=float)
    if c.price_max is not None:
        miss += np.maximum(0.0, price - c.price_max) / c.price_max
    if c.price_min is not None:
        miss += np.maximum(0.0, c.price_min - price) / c.price_min
    if c.min_ram_gb is not None:
        miss += np.maximum(0.0, c.min_ram_gb - rows["ram_gb"].to_numpy(dtype=float)) / c.min_ram_gb
    if c.min_storage_gb is not None:
        storage = rows["storage_gb"].to_numpy(dtype=float)
        miss += np.maximum(0.0, c.min_storage_gb - storage) / c.min_storage_gb
    return miss


def _percentile(values: np.ndarray) -> np.ndarray:
    """Rank of each value within the array, scaled to (0, 1]. Ties share a rank."""
    return pd.Series(values).rank(pct=True, method="average").to_numpy()


def _spread(values: np.ndarray) -> np.ndarray:
    """Min-max scale to 0..1. Embedding similarities sit in a narrow band, so raw
    values would barely influence a blended score."""
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:
        return np.full(len(values), 0.5)
    return (values - low) / (high - low)
