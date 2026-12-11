"""Estimate validation wall time from sampled T4 embeddings and full-width ranking."""

import argparse
import json
import random
import time
import tomllib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from product_retrieval.data import Query, evaluation_catalog
from product_retrieval.dense import embed
from product_retrieval.evaluation import top


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--products-per-locale", type=int, default=8192)
    args = parser.parse_args()
    if args.products_per_locale <= 0:
        parser.error("Use a positive product sample size")

    started = time.monotonic()
    catalog = json.loads((args.data / "catalog.json").read_text())
    queries = [Query(**q) for q in json.loads((args.data / "queries.json").read_text())]
    products = evaluation_catalog(catalog, queries, "validation")
    spec = tomllib.loads(Path("configs/experiments.toml").read_text())["model"]
    model = SentenceTransformer(
        spec["id"],
        revision=spec["revision"],
        device=args.device,
        model_kwargs={"use_safetensors": True},
    )
    model.max_seq_length = spec["max_length"]
    embed(model, ["catalog validation warmup"] * 64)
    setup_seconds = time.monotonic() - started
    rng = random.Random(2026)
    measurements = {}
    for locale, items in products.items():
        sampled = rng.sample(sorted(items), min(len(items), args.products_per_locale))
        start = time.monotonic()
        vectors = embed(model, [items[key] for key in sampled])
        embed_seconds = time.monotonic() - start

        # Repeat sampled vectors to match the actual catalog width for matrix scoring.
        # This is a timing probe. Repeated candidates have no relevance judgments.
        repeats = (len(items) + len(sampled) - 1) // len(sampled)
        full_width = np.tile(vectors, (repeats, 1))[: len(items)]
        query_pool = [
            q.text for q in queries if q.split == "validation" and q.locale == locale
        ]
        query_sample = rng.sample(query_pool, min(160, len(query_pool)))
        start = time.monotonic()
        for offset in range(0, len(query_sample), 32):
            scores = embed(model, query_sample[offset : offset + 32]) @ full_width.T
            for row in scores:
                top(row, 100)
        rank_seconds = time.monotonic() - start
        measurements[locale] = {
            "catalog_size": len(items),
            "products_sampled": len(sampled),
            "embedding_sample_s": embed_seconds,
            "projected_embedding_s": embed_seconds * len(items) / len(sampled),
            "validation_queries": len(query_pool),
            "queries_sampled": len(query_sample),
            "ranking_sample_s": rank_seconds,
            "projected_ranking_s": rank_seconds * len(query_pool) / len(query_sample),
        }
    projected_validation = sum(
        row["projected_embedding_s"] + row["projected_ranking_s"]
        for row in measurements.values()
    )
    result = {
        "sample_seed": 2026,
        "setup_seconds": setup_seconds,
        "by_locale": measurements,
        "projected_validation_s": projected_validation,
        "device": args.device,
        "profile_wall_s": time.monotonic() - started,
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
