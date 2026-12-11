"""Validate the pinned release and prepare a query-disjoint catalog benchmark."""

import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

REVISION = "7916cdf6ab75a462e77f20ab40428a10923998d5"
FILES = {
    "examples": (
        51286808,
        "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    ),
    "products": (
        1108857465,
        "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
    ),
}
LOCALES = ("us", "es", "jp")
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


@dataclass
class Query:
    locale: str
    text: str
    split: str
    labels: dict[str, str]


def evaluation_catalog(
    catalog: dict[str, dict[str, str]], queries: list[Query], split: str
) -> dict[str, dict[str, str]]:
    active = {query.locale for query in queries if query.split == split}
    result: dict[str, dict[str, str]] = {locale: {} for locale in sorted(active)}
    for query in queries:
        if query.locale in active and (split == "test" or query.split != "test"):
            products = catalog[query.locale]
            result[query.locale].update((key, products[key]) for key in query.labels)
    return result


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stable_hash(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")


def prepare(raw: Path, output: Path, *, verify_release: bool = True) -> dict:
    paths = {kind: raw / f"shopping_queries_dataset_{kind}.parquet" for kind in FILES}
    if verify_release:
        for kind, path in paths.items():
            size, checksum = FILES[kind]
            if path.stat().st_size != size or digest(path) != checksum:
                raise ValueError(f"Release integrity mismatch for {path.name}")

    queries: dict[tuple[str, str, str], Query] = {}
    official_groups: dict[str, set[str]] = defaultdict(set)
    locales: dict[str, set[str]] = defaultdict(set)
    query_ids: dict[str, tuple[str, str, str]] = {}
    example_ids: set[str] = set()
    counts: Counter = Counter()
    cols = [
        "example_id",
        "query_id",
        "query",
        "product_id",
        "product_locale",
        "esci_label",
        "small_version",
        "split",
    ]
    for batch in pq.ParquetFile(paths["examples"]).iter_batches(columns=cols):
        for row in batch.to_pylist():
            if row["small_version"] != 1:
                continue
            locale, split, label = (
                row["product_locale"],
                row["split"],
                row["esci_label"],
            )
            if (
                locale not in LOCALES
                or split not in {"train", "test"}
                or label not in GAIN
            ):
                raise ValueError(
                    f"Unexpected locale/split/label: {locale}/{split}/{label}"
                )
            if any(
                row[key] is None
                for key in ("query", "query_id", "product_id", "example_id")
            ):
                raise ValueError("Null required judgment field")
            text = normalized(row["query"])
            if not text or not row["product_id"]:
                raise ValueError("Empty query or product ID")
            identity = (locale, text, split)
            query_id = str(row["query_id"])
            if query_ids.setdefault(query_id, identity) != identity:
                raise ValueError(f"Inconsistent query ID: {query_id}")
            example_id = str(row["example_id"])
            if example_id in example_ids:
                raise ValueError(f"Duplicate example ID: {example_id}")
            example_ids.add(example_id)
            counts[f"{locale}/{split}/{label}"] += 1
            official_groups[text].add(split)
            locales[text].add(locale)
            key = (locale, text, split)
            query = queries.setdefault(key, Query(locale, text, split, {}))
            product = row["product_id"]
            if product in query.labels:
                counts["duplicate_normalized_query_product"] += 1
                previous = query.labels[product]
                if previous != label:
                    counts["conflicting_normalized_query_product"] += 1
                label = max((label, previous), key=GAIN.__getitem__)
            query.labels[product] = label

    if verify_release and (len(example_ids), len(query_ids)) != (1118011, 48300):
        raise ValueError("Task 1 release counts disagree with upstream")
    needed = defaultdict(set)
    splits = defaultdict(set)
    kept = []
    for query in sorted(queries.values(), key=lambda q: (q.locale, q.text, q.split)):
        if query.split == "train":
            if "test" in official_groups[query.text]:
                counts["removed_train_collision_groups"] += 1
                continue
            if stable_hash("esci-validation-v1:" + query.text) % 10 == 0:
                query.split = "validation"
        for product in query.labels:
            needed[query.locale].add(product)
            splits[query.split].add((query.locale, product))
        kept.append(query)

    catalog: dict[str, dict[str, str]] = {locale: {} for locale in LOCALES}
    cols = [
        "product_locale",
        "product_id",
        "product_title",
        "product_brand",
        "product_color",
    ]
    for batch in pq.ParquetFile(paths["products"]).iter_batches(columns=cols):
        for row in batch.to_pylist():
            locale, product = row["product_locale"], row["product_id"]
            if product not in needed.get(locale, ()):
                continue
            if product in catalog[locale]:
                raise ValueError(f"Duplicate catalog key: {locale}/{product}")
            title = row["product_title"]
            if not title or not normalized(title):
                counts["missing_title"] += 1
            catalog[locale][product] = " ".join(
                row[field].strip()
                for field in cols[2:]
                if row[field] and row[field].strip()
            )
    for locale, products in needed.items():
        if products != catalog[locale].keys():
            raise ValueError(f"Missing catalog products for {locale}")
    audit = {
        "dataset_revision": REVISION if verify_release else "fixture",
        "protocol": "catalog-v1",
        "judgments": dict(counts),
        "cross_locale_query_groups": sum(
            len(values) > 1 for values in locales.values()
        ),
        "official_train_test_collision_texts": sum(
            len(values) > 1 for values in official_groups.values()
        ),
        "query_counts": dict(Counter(f"{q.split}/{q.locale}" for q in kept)),
        "product_overlap": {
            f"{a}/{b}": len(splits[a] & splits[b])
            for a, b in itertools.combinations(("train", "validation", "test"), 2)
        },
        "duplicate_product_text": {
            locale: len(products) - len(set(map(normalized, products.values())))
            for locale, products in catalog.items()
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, value in {
        "catalog": catalog,
        "queries": [vars(q) for q in kept],
        "audit": audit,
    }.items():
        (output / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True)
        )
    return audit


def tokens(text: str) -> list[str]:
    # Character tokens make the reference usable for Japanese without a dictionary.
    return re.findall(
        r"[\u3040-\u30ff\u3400-\u9fff]|[^\W_]+",
        re.sub(r"([\u3040-\u30ff\u3400-\u9fff])", r" \1 ", normalized(text)),
    )
