from pathlib import Path

import pandas as pd
import pytest

from techbot.catalog import load_catalog
from techbot.pipeline import Pipeline
from techbot.retrieval.index import LexicalEncoder

PRODUCTS_CSV = Path(__file__).resolve().parents[1] / "data" / "processed" / "products.csv"


@pytest.fixture(scope="session")
def catalog() -> pd.DataFrame:
    """The packaged catalog, loaded once per test session."""
    return load_catalog(PRODUCTS_CSV)


@pytest.fixture(scope="session")
def encoder() -> LexicalEncoder:
    """The keyword encoder: no model download, deterministic, fast."""
    return LexicalEncoder()


@pytest.fixture(scope="session")
def pipeline(catalog, encoder) -> Pipeline:
    """A pipeline over the packaged catalog. Pipelines hold no per-conversation state."""
    return Pipeline(catalog, encoder)
