from pathlib import Path

import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("faiss")

import json  # noqa: E402

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from product_retrieval.data import Query  # noqa: E402
from product_retrieval.dense import embed  # noqa: E402
from product_retrieval.service import app, build  # noqa: E402
from product_retrieval.training import export_checkpoint, train  # noqa: E402


@pytest.fixture
def local_model(tmp_path: Path) -> Path:
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "red",
        "blue",
        "shoes",
        "boots",
    ]
    base = tmp_path / "bert"
    base.mkdir()
    vocab = base / "vocab.txt"
    vocab.write_text("\n".join(vocabulary) + "\n")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(str(base))
    BertModel(
        BertConfig(
            vocab_size=len(vocabulary),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=24,
        )
    ).save_pretrained(str(base))
    model = SentenceTransformer(str(base), device="cpu", local_files_only=True)
    path = tmp_path / "encoder"
    model.save_pretrained(str(path))
    return path


def test_versioned_faiss_bundle(tmp_path: Path, local_model: Path) -> None:
    root = tmp_path / "bundle"
    build(local_model, {"us": {"a": "red shoes", "b": "blue boots"}}, root)
    first, second = TestClient(app(root)), TestClient(app(root))
    result = first.get("/retrieve", params={"q": "red shoes", "k": 1}).json()
    assert result == second.get("/retrieve", params={"q": "red shoes", "k": 1}).json()
    assert result["hits"][0]["product_id"] == "a"
    assert result["version"] == first.get("/health").json()["version"]
    (root / "us.json").write_text("[]")
    with pytest.raises(ValueError, match="integrity"):
        app(root)


def test_recovery_matches_uninterrupted_cpu(tmp_path: Path, local_model: Path) -> None:
    from product_retrieval.bundle import pack, restore

    data = tmp_path / "data"
    data.mkdir()
    catalog = {"us": {"a": "red shoes", "b": "blue boots"}}
    queries = [
        Query("us", "red shoes", "train", {"a": "E", "b": "I"}),
        Query("us", "blue boots", "train", {"a": "I", "b": "E"}),
        Query("us", "red boots", "validation", {"a": "E", "b": "I"}),
    ]
    for name, value in {
        "audit": {},
        "catalog": catalog,
        "queries": [vars(q) for q in queries],
    }.items():
        (data / f"{name}.json").write_text(json.dumps(value))
    config = tmp_path / "run.toml"
    config.write_text(f"""
[model]
id = "{local_model}"
revision = "local"
max_length = 16
[training]
epochs = 2
batch_size = 2
accumulation = 1
learning_rate = 0.001
warmup_fraction = 0.1
patience = 1
temperature = 0.05
[experiment.E2]
negative = "hard"
fraction = 1.0
locales = ["us"]
""")
    full, paused, recovered = (
        tmp_path / name for name in ("full", "paused", "recovered")
    )
    train(data, config, full, "E2", 17, "cpu")
    train(data, config, paused, "E2", 17, "cpu", max_steps=1)
    archive = tmp_path / "run.zip"
    pack(paused, archive)
    restore(archive, recovered)
    train(data, config, recovered, "E2", 17, "cpu", resume=True)

    def saved(path: Path) -> np.ndarray:
        best = json.loads((path / "best.json").read_text())["model"]
        model = SentenceTransformer(str(path / best), local_files_only=True)
        return embed(model, ["red shoes", "blue boots"])

    np.testing.assert_array_equal(saved(full), saved(recovered))
    full_export, recovered_export = (
        tmp_path / "full-export",
        tmp_path / "recovered-export",
    )
    for run, output in ((full, full_export), (recovered, recovered_export)):
        export_checkpoint(run / "latest.pt", output)
    texts = ["red shoes", "blue boots"]
    first = SentenceTransformer(str(full_export), local_files_only=True)
    second = SentenceTransformer(str(recovered_export), local_files_only=True)
    np.testing.assert_array_equal(embed(first, texts), embed(second, texts))
