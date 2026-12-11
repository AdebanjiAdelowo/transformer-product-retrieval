import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from product_retrieval.bundle import pack, restore
from product_retrieval.data import prepare, stable_hash, tokens
from product_retrieval.evaluation import bm25, bootstrap, metrics


def test_preparation_preserves_test_and_groups_normalized_queries(
    tmp_path: Path,
) -> None:
    holdout = next(
        f"valid {i}"
        for i in range(100)
        if stable_hash(f"esci-validation-v1:valid {i}") % 10 == 0
    )
    examples = [
        ("ＫＥＴＴＬＥ", "us", "train", "a"),
        ("kettle", "es", "test", "b"),
        (holdout, "us", "train", "a"),
        (" " + holdout.upper(), "jp", "train", "c"),
    ]
    prefix = "shopping_queries_dataset_"
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    example_id=i,
                    query_id=i,
                    query=text,
                    product_locale=locale,
                    split=split,
                    product_id=product,
                    esci_label="E",
                    small_version=1,
                )
                for i, (text, locale, split, product) in enumerate(examples)
            ]
        ),
        tmp_path / f"{prefix}examples.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    product_locale=locale,
                    product_id=product,
                    product_title=text,
                    product_brand=None,
                    product_color=None,
                )
                for text, locale, _, product in examples[:2] + examples[3:]
            ]
        ),
        tmp_path / f"{prefix}products.parquet",
    )
    out = tmp_path / "prepared"
    audit = prepare(tmp_path, out, verify_release=False)
    assert audit["cross_locale_query_groups"] == 2
    assert audit["judgments"]["removed_train_collision_groups"] == 1
    assert audit["query_counts"] == {
        "validation/us": 1,
        "validation/jp": 1,
        "test/es": 1,
    }
    with pytest.raises(ValueError, match="integrity"):
        prepare(tmp_path, tmp_path / "rejected")


def test_rank_metrics_and_bootstrap() -> None:
    assert tokens("青い靴 red") == ["青", "い", "靴", "red"]
    rank = bm25({"a": "blue shoes", "b": "red shoes", "c": "red shoes"})
    assert rank(["red"], 2) == [["b", "c"]]
    result = metrics({"b": "E", "c": "S"}, ["a", "c", "b"])
    assert result["recall@10"] == 1
    assert result["mrr@10"] == pytest.approx(1 / 3)
    assert 0 < result["ndcg@10"] < 1
    row = {"locale": "us", "query": "shoes", "metrics": result}
    assert bootstrap([row], [row], repetitions=10)["mrr@10"]["ci95"] == [0, 0]
    with pytest.raises(ValueError):
        bootstrap([row], [row | {"query": "boots"}], repetitions=10)


def test_archive_recovery_and_corruption(tmp_path: Path) -> None:
    source = tmp_path / "run"
    source.mkdir()
    (source / "latest.pt").write_bytes(b"checkpoint")
    archive = tmp_path / "checkpoint.zip"
    pack(source, archive)
    target = tmp_path / "new-session"
    restore(archive, target)
    assert (target / "latest.pt").read_bytes() == b"checkpoint"
    tampered = tmp_path / "tampered.zip"
    with ZipFile(archive) as original, ZipFile(tampered, "w") as modified:
        modified.writestr("_sha256.json", original.read("_sha256.json"))
        modified.writestr("latest.pt", b"altered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore(tampered, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    with ZipFile(tmp_path / "unsafe.zip", "w") as unsafe:
        unsafe.writestr("../escape", "bad")
        unsafe.writestr("_sha256.json", json.dumps({}))
    with pytest.raises(ValueError, match="Unsafe"):
        restore(tmp_path / "unsafe.zip", tmp_path / "bad")
