"""Build and load immutable locale-specific FAISS bundles."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import faiss
from fastapi import FastAPI, HTTPException, Query
from sentence_transformers import SentenceTransformer

from .data import digest, normalized
from .dense import embed


def fingerprint(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def build(model_path: Path, catalog: dict[str, dict[str, str]], output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    model = SentenceTransformer(str(model_path), local_files_only=True, device="cpu")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        model.save_pretrained(str(staged / "model"), safe_serialization=True)
        for locale, products in catalog.items():
            if not products:
                continue
            ids = sorted(products)
            index = faiss.IndexFlatIP(model.get_embedding_dimension())
            for start in range(0, len(ids), 1024):
                vectors = embed(
                    model, [products[key] for key in ids[start : start + 1024]]
                )
                index.add(vectors)
            faiss.write_index(index, str(staged / f"{locale}.faiss"))
            (staged / f"{locale}.json").write_text(json.dumps(ids))
        (staged / "manifest.json").write_text(
            json.dumps({"format": 1, "files": fingerprint(staged)})
        )
        staged.rename(output)


def app(root: Path) -> FastAPI:
    from .data import LOCALES

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    actual = fingerprint(root)
    version = actual.pop("manifest.json")
    if manifest["format"] != 1 or manifest["files"] != actual:
        raise ValueError("Bundle integrity verification failed")
    model = SentenceTransformer(
        str(root / "model"), local_files_only=True, device="cpu"
    )
    indexes = {}
    for locale in LOCALES:
        index_path = root / f"{locale}.faiss"
        if index_path.exists():
            index = faiss.read_index(str(index_path))
            ids = json.loads((root / f"{locale}.json").read_text())
            if index.ntotal != len(ids) or index.d != model.get_embedding_dimension():
                raise ValueError(f"Index mapping or dimension mismatch for {locale}")
            indexes[locale] = (index, ids)
    api = FastAPI(title="Product Retrieval", version=version)

    @api.get("/health")
    def health() -> dict:
        return {"version": version, "locales": sorted(indexes)}

    @api.get("/retrieve")
    def retrieve(
        q: Annotated[str, Query(min_length=1, max_length=512)],
        locale: str = "us",
        k: Annotated[int, Query(ge=1, le=100)] = 10,
    ) -> dict:
        if locale not in indexes or not q.strip():
            raise HTTPException(422, "Unknown locale or empty query")
        index, ids = indexes[locale]
        scores, rows = index.search(embed(model, [normalized(q)]), min(k, len(ids)))
        return {
            "version": version,
            "hits": [
                {"product_id": ids[row], "score": float(score)}
                for row, score in zip(rows[0], scores[0], strict=True)
            ],
        }

    return api
