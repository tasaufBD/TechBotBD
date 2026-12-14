import logging

import numpy as np
import pytest

from techbot.retrieval import index as index_module
from techbot.retrieval.index import LEXICAL, LexicalEncoder, VectorIndex, create_encoder

PASSAGES = [
    "Samsung Galaxy S25 FE smartphone 8GB RAM 50MP camera 4900mAh battery",
    "ASUS TUF Gaming F15 laptop Nvidia RTX 3050 graphics 16GB RAM",
    "Apple iPhone 17e smartphone 48MP camera",
    "Lenovo IdeaPad Slim 3 laptop 8GB RAM 512GB SSD",
]


class TestLexicalEncoder:
    def test_vectors_are_unit_length(self):
        vectors = LexicalEncoder().encode_passages(PASSAGES)
        assert vectors.shape == (4, 2048)
        assert vectors.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)

    def test_is_deterministic_across_instances(self):
        a = LexicalEncoder().encode_passages(PASSAGES)
        b = LexicalEncoder().encode_passages(PASSAGES)
        np.testing.assert_array_equal(a, b)

    def test_overlapping_words_rank_first(self):
        enc = LexicalEncoder()
        passages = enc.encode_passages(PASSAGES)
        sims = passages @ enc.encode_queries(["gaming laptop with rtx graphics"])[0]
        assert int(np.argmax(sims)) == 1

    def test_tolerates_a_typo(self):
        enc = LexicalEncoder()
        passages = enc.encode_passages(PASSAGES)
        sims = passages @ enc.encode_queries(["samsng galaxi"])[0]
        assert int(np.argmax(sims)) == 0

    def test_empty_text_gives_a_zero_vector_not_nan(self):
        enc = LexicalEncoder()
        enc.encode_passages(PASSAGES)
        vector = enc.encode_queries([""])[0]
        assert not np.isnan(vector).any()


class TestVectorIndex:
    @pytest.fixture
    def vectors(self):
        rng = np.random.default_rng(0)
        raw = rng.normal(size=(50, 16)).astype(np.float32)
        return raw / np.linalg.norm(raw, axis=1, keepdims=True)

    def test_backends_agree(self, vectors):
        query = vectors[7]
        with_faiss = VectorIndex(vectors, use_faiss=True)
        without = VectorIndex(vectors, use_faiss=False)
        assert with_faiss.backend == "faiss"
        assert without.backend == "numpy"
        np.testing.assert_allclose(with_faiss.scores(query), without.scores(query), atol=1e-5)
        ids_a, _ = with_faiss.search(query, 5)
        ids_b, _ = without.search(query, 5)
        np.testing.assert_array_equal(ids_a, ids_b)
        assert ids_a[0] == 7  # a vector is most similar to itself

    def test_restricting_to_ids(self, vectors):
        index = VectorIndex(vectors)
        allowed = np.array([3, 10, 20, 30])
        ids, scores = index.search(vectors[10], 10, ids=allowed)
        assert set(ids) == set(allowed)
        assert ids[0] == 10
        assert list(scores) == sorted(scores, reverse=True)

    def test_scores_align_with_the_requested_ids(self, vectors):
        index = VectorIndex(vectors)
        ids = np.array([5, 1, 9])
        np.testing.assert_allclose(
            index.scores(vectors[0], ids), (vectors @ vectors[0])[ids], atol=1e-6
        )

    def test_k_larger_than_the_index(self, vectors):
        ids, _ = VectorIndex(vectors).search(vectors[0], 500)
        assert len(ids) == 50

    def test_empty_index_and_empty_subset(self):
        empty = VectorIndex(np.empty((0, 16), dtype=np.float32))
        ids, scores = empty.search(np.zeros(16, dtype=np.float32), 5)
        assert len(ids) == len(scores) == 0
        rows = np.eye(4, dtype=np.float32)
        ids, _ = VectorIndex(rows).search(rows[0], 3, ids=np.array([], dtype=int))
        assert len(ids) == 0

    def test_rejects_non_2d_input(self):
        with pytest.raises(ValueError, match="2-D"):
            VectorIndex(np.zeros(4))


def test_failure_to_load_the_model_degrades_to_the_lexical_encoder(monkeypatch, caplog):
    def explode(self, model_name):
        raise OSError("no network")

    monkeypatch.setattr(index_module.SentenceTransformerEncoder, "__init__", explode)
    with caplog.at_level(logging.WARNING, logger="techbot.retrieval.index"):
        encoder = create_encoder("intfloat/multilingual-e5-small")
    assert encoder.mode == LEXICAL
    assert "Falling back to keyword matching" in caplog.text
    assert "no network" in caplog.text
