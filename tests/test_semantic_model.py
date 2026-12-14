"""Tests that load the real embedding model.

They are skipped by default because the first run downloads about 120 MB. Run them with

    pytest -m slow

They check that the model behaves the way the retrieval code assumes: unit-length
vectors, English and Bangla queries landing near the right products, and the full
pipeline working end to end with the real encoder.
"""

import numpy as np
import pytest

from techbot.pipeline import Pipeline
from techbot.retrieval.index import SEMANTIC, create_encoder

pytestmark = pytest.mark.slow

MODEL = "intfloat/multilingual-e5-small"

PASSAGES = {
    "gaming_laptop": "ASUS TUF Gaming F15 laptop. Nvidia RTX 3050 graphics. 16GB RAM. 15.6 inch display",
    "camera_phone": "Samsung Galaxy A57 smartphone. 108MP camera. 5000mAh battery",
    "office_laptop": "Lenovo IdeaPad Slim 3 laptop. Core i5 processor. 8GB RAM. 512GB SSD storage",
}


@pytest.fixture(scope="module")
def real_encoder():
    encoder = create_encoder(MODEL)
    if encoder.mode != SEMANTIC:
        pytest.skip("the embedding model could not be loaded (offline?)")
    return encoder


def nearest(encoder, query: str) -> str:
    keys = list(PASSAGES)
    vectors = encoder.encode_passages([PASSAGES[k] for k in keys])
    scores = vectors @ encoder.encode_queries([query])[0]
    return keys[int(np.argmax(scores))]


def test_vectors_are_unit_length(real_encoder):
    vectors = real_encoder.encode_passages(list(PASSAGES.values()))
    assert vectors.shape[0] == 3
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("gaming laptop with graphics card", "gaming_laptop"),
        ("phone with a great camera", "camera_phone"),
        ("laptop for office work and students", "office_laptop"),
        ("ভালো ক্যামেরার ফোন", "camera_phone"),
        ("গেমিং ল্যাপটপ", "gaming_laptop"),
    ],
)
def test_queries_land_near_the_right_product(real_encoder, query, expected):
    assert nearest(real_encoder, query) == expected


def test_full_pipeline_with_the_real_encoder(real_encoder, catalog):
    pipeline = Pipeline(catalog, real_encoder)
    plan = pipeline.plan("best camera phone under 40k")
    assert plan.retrieval_mode == SEMANTIC
    assert plan.products
    assert all(p.category == "smartphone" and p.price_bdt <= 40_000 for p in plan.products)
