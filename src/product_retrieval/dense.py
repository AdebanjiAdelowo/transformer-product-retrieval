"""Shared batched encoder and exact dense benchmark ranker."""

from collections.abc import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from .evaluation import Ranker, top


def embed(
    model: SentenceTransformer, texts: Sequence[str], batch_size: int = 64
) -> np.ndarray:
    return model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def dense_ranker(model: SentenceTransformer, catalog: dict[str, str]) -> Ranker:
    ids = sorted(catalog)
    vectors = embed(model, [catalog[key] for key in ids])

    def rank(queries: Sequence[str], k: int) -> list[list[str]]:
        scores = embed(model, queries) @ vectors.T
        return [[ids[index] for index in top(row, k)] for row in scores]

    return rank
