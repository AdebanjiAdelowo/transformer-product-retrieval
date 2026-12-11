"""Exact catalog evaluation, with fixed ranking ties and paired query resampling."""

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from .data import GAIN, Query, tokens

Ranker = Callable[[Sequence[str], int], list[list[str]]]


def bm25(catalog: dict[str, str]) -> Ranker:
    ids = sorted(catalog)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lengths = []
    for index, key in enumerate(ids):
        terms = tokens(catalog[key])
        lengths.append(len(terms))
        for term, count in Counter(terms).items():
            postings[term].append((index, count))
    average = max(float(np.mean(lengths)), 1.0)
    length_array = np.asarray(lengths)
    weights = {}
    for term, entries in postings.items():
        rows, counts = map(np.asarray, zip(*entries, strict=True))
        idf = math.log1p((len(ids) - len(rows) + 0.5) / (len(rows) + 0.5))
        norm = 1.2 * (0.25 + 0.75 * length_array[rows] / average)
        weights[term] = (rows, idf * counts * 2.2 / (counts + norm))

    def rank(queries: Sequence[str], k: int) -> list[list[str]]:
        result = []
        for query in queries:
            scores = np.zeros(len(ids))
            for term in sorted(set(tokens(query)) & weights.keys()):
                rows, weight = weights[term]
                scores[rows] += weight
            result.append([ids[i] for i in top(scores, k)])
        return result

    return rank


def top(scores: NDArray, k: int) -> NDArray:
    k = min(k, len(scores))
    threshold = np.partition(scores, len(scores) - k)[-k]
    above = np.flatnonzero(scores > threshold)
    ties = np.flatnonzero(scores == threshold)[: k - len(above)]
    selected = np.concatenate((above, ties))
    return selected[np.lexsort((selected, -scores[selected]))]


def metrics(labels: dict[str, str], ranked: list[str]) -> dict[str, float]:
    relevant = {key for key, label in labels.items() if label == "E"}
    result = {
        f"recall@{k}": len(set(ranked[:k]) & relevant) / max(1, len(relevant))
        for k in (10, 50, 100)
    }
    result["mrr@10"] = next(
        (1 / i for i, key in enumerate(ranked[:10], 1) if key in relevant), 0.0
    )

    def dcg(gains: Sequence[float]) -> float:
        return sum(gain / math.log2(i + 2) for i, gain in enumerate(gains[:10]))

    ideal = dcg(sorted((GAIN[label] for label in labels.values()), reverse=True))
    result["ndcg@10"] = (
        dcg([GAIN[labels.get(key, "I")] for key in ranked[:10]]) / ideal
        if ideal
        else 0.0
    )
    return result


def evaluate(queries: list[Query], rankers: dict[str, Ranker]) -> list[dict]:
    rows = []
    for locale, ranker in rankers.items():
        group = [query for query in queries if query.locale == locale]
        for offset in range(0, len(group), 32):
            subset = group[offset : offset + 32]
            rankings = ranker([query.text for query in subset], 100)
            for query, ranking in zip(subset, rankings, strict=True):
                rows.append(
                    {
                        "locale": locale,
                        "query": query.text,
                        "metrics": metrics(query.labels, ranking),
                        "top10": ranking[:10],
                        "top_label": query.labels.get(ranking[0], "unjudged")
                        if ranking
                        else None,
                        "known_exact": sum(
                            label == "E" for label in query.labels.values()
                        ),
                        "unjudged_at10": sum(
                            key not in query.labels for key in ranking[:10]
                        ),
                    }
                )
    if len(rows) != len(queries) or not rows:
        raise ValueError(
            "Evaluation requires a ranker for every query locale and a nonempty split"
        )
    return rows


def summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    locales = sorted({row["locale"] for row in rows})
    groups = {"all": rows} | {
        locale: [r for r in rows if r["locale"] == locale] for locale in locales
    }
    return {
        name: {
            metric: float(np.mean([r["metrics"][metric] for r in group]))
            for metric in rows[0]["metrics"]
        }
        for name, group in groups.items()
    }


def bootstrap(
    reference: list[dict],
    candidate: list[dict],
    seed: int = 2026,
    repetitions: int = 2000,
) -> dict:
    def keyed(rows: list[dict]) -> dict:
        return {(row["locale"], row["query"]): row["metrics"] for row in rows}

    before, after = keyed(reference), keyed(candidate)
    if (
        not before
        or before.keys() != after.keys()
        or len(before) != len(reference)
        or len(after) != len(candidate)
    ):
        raise ValueError("Bootstrap requires the same unique queries")
    keys = sorted(before)
    rng = np.random.default_rng(seed)
    names = list(reference[0]["metrics"])
    deltas = np.array([[after[key][m] - before[key][m] for m in names] for key in keys])
    # Cluster identical normalized text across locales, retaining macro-query weighting.
    groups: dict[str, list[int]] = defaultdict(list)
    for index, (_, query) in enumerate(keys):
        groups[query].append(index)
    sums = np.array([deltas[indices].sum(axis=0) for indices in groups.values()])
    sizes = np.array([len(indices) for indices in groups.values()])
    draws = []
    for _ in range(repetitions):
        indices = rng.integers(len(groups), size=len(groups))
        draws.append(sums[indices].sum(axis=0) / sizes[indices].sum())
    low, high = np.quantile(draws, (0.025, 0.975), axis=0)
    return {
        name: {"delta": float(mean), "ci95": [float(lo), float(hi)]}
        for name, mean, lo, hi in zip(
            names, deltas.mean(axis=0), low, high, strict=True
        )
    }
