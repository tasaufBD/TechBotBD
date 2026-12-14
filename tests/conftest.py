from pathlib import Path

import pandas as pd
import pytest

from techbot.catalog import load_catalog

PRODUCTS_CSV = Path(__file__).resolve().parents[1] / "data" / "processed" / "products.csv"


@pytest.fixture(scope="session")
def catalog() -> pd.DataFrame:
    """The packaged catalog, loaded once per test session."""
    return load_catalog(PRODUCTS_CSV)
