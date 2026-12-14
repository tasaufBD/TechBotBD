"""Text encoders and the vector index.

Two encoders implement the same small interface:

* ``SentenceTransformerEncoder``: the real multilingual embedding model.
* ``LexicalEncoder``: a hashed bag-of-words encoder with no model download. It is the
  fallback when the embedding model cannot be loaded (first run offline, missing
  dependency) and the encoder used by the fast test suite.

``VectorIndex`` wraps FAISS, with a NumPy implementation behind the same interface for
environments where FAISS cannot be installed. Both are exact (brute force); at catalog
scale that is the right trade, and FAISS keeps the door open for larger catalogs.
"""

from __future__ import annotations

import logging
import math
import re
import zlib
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

SEMANTIC = "semantic"
LEXICAL = "lexical"


class Encoder(Protocol):
    """Turns text into L2-normalised vectors, so a dot product is cosine similarity."""

    name: str
    mode: str  # SEMANTIC or LEXICAL

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """The multilingual embedding model, loaded through sentence-transformers."""

    mode = SEMANTIC

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, kept lazy

        self.name = model_name
        self._model = SentenceTransformer(model_name)
        # E5 models were trained with these prefixes and perform noticeably worse without.
        if "e5" in model_name.lower():
            self._query_prefix, self._passage_prefix = "query: ", "passage: "
        else:
            self._query_prefix = self._passage_prefix = ""

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self._passage_prefix + t for t in texts])

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self._query_prefix + t for t in texts])

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class LexicalEncoder:
    """Hashed bag-of-words encoder with IDF weighting. No model, no download.

    ``encode_passages`` learns the IDF weights from the corpus it is given, so call it
    once with the whole catalog before encoding queries.
    """

    mode = LEXICAL
    _WORD = re.compile(r"[a-z0-9]+|[\u0980-\u09ff]+")

    def __init__(self, dim: int = 2048) -> None:
        self.name = f"hashing-{dim}"
        self._dim = dim
        self._idf: dict[str, float] = {}
        self._unseen_idf = 1.0

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        features = [self._features(t) for t in texts]
        document_frequency: Counter[str] = Counter()
        for doc in features:
            document_frequency.update(doc.keys())
        n = len(features)
        self._idf = {f: math.log((1 + n) / (1 + c)) + 1 for f, c in document_frequency.items()}
        self._unseen_idf = math.log(1 + n) + 1
        return self._vectorize(features)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._vectorize([self._features(t) for t in texts])

    def _features(self, text: str) -> dict[str, float]:
        """Term weights: words, word pairs and character trigrams (typo tolerance)."""
        words = self._WORD.findall(text.lower())
        weights: Counter[str] = Counter()
        for word in words:
            weights[word] += 1.0
            if len(word) >= 5:
                padded = f"#{word}#"
                for i in range(len(padded) - 2):
                    weights[f"~{padded[i : i + 3]}"] += 0.25
        for first, second in zip(words, words[1:], strict=False):
            weights[f"{first}_{second}"] += 0.6
        return dict(weights)

    def _vectorize(self, documents: list[dict[str, float]]) -> np.ndarray:
        matrix = np.zeros((len(documents), self._dim), dtype=np.float32)
        for row, doc in enumerate(documents):
            for feature, weight in doc.items():
                code = zlib.crc32(feature.encode("utf-8"))
                sign = 1.0 if zlib.crc32(b"s" + feature.encode("utf-8")) & 1 else -1.0
                idf = self._idf.get(feature, self._unseen_idf)
                matrix[row, code % self._dim] += sign * (1 + math.log(weight)) * idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)


def create_encoder(model_name: str) -> Encoder:
    """Load the embedding model, or fall back to the lexical encoder with a warning."""
    try:
        encoder = SentenceTransformerEncoder(model_name)
    except Exception as exc:  # any load failure should degrade gracefully, not crash the app
        logger.warning(
            "Could not load embedding model %r (%s: %s). Falling back to keyword matching, "
            "which is less accurate for Bangla queries.",
            model_name,
            type(exc).__name__,
            exc,
        )
        return LexicalEncoder()
    logger.info("Loaded embedding model %s", model_name)
    return encoder


class VectorIndex:
    """Exact inner-product index over unit vectors (cosine similarity)."""

    def __init__(self, vectors: np.ndarray, *, use_faiss: bool = True) -> None:
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got shape {matrix.shape}")
        self._vectors = matrix
        self._faiss = None
        if use_faiss and len(matrix):
            try:
                import faiss

                index = faiss.IndexFlatIP(matrix.shape[1])
                index.add(matrix)
                self._faiss = index
            except ImportError:
                logger.warning("faiss is not installed; using the NumPy index instead")

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def __len__(self) -> int:
        return len(self._vectors)

    def scores(self, query: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        """Similarity of ``query`` to every row, or to the rows in ``ids`` (same order).

        Unfiltered scoring goes through FAISS. Scoring a filtered subset uses the stored
        vectors directly, which is cheaper than searching everything and discarding.
        """
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if ids is not None:
            return self._vectors[ids] @ q
        if self._faiss is None:
            return self._vectors @ q
        similarity, order = self._faiss.search(q.reshape(1, -1), len(self))
        out = np.empty(len(self), dtype=np.float32)
        out[order[0]] = similarity[0]
        return out

    def search(
        self, query: np.ndarray, k: int, ids: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top ``k`` (row ids, scores), best first. ``ids`` restricts the search."""
        pool = np.arange(len(self)) if ids is None else np.asarray(ids)
        if len(pool) == 0 or k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        scores = self.scores(query, ids)
        order = np.argsort(-scores, kind="stable")[:k]
        return pool[order], scores[order]
