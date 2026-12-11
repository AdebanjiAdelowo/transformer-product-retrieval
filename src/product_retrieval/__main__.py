"""Command-line entry points for preparation, experiments, reports and deployment."""

import argparse
import json
import resource
import sys
import time
import tomllib
from pathlib import Path

from .bundle import fingerprint, pack, restore
from .data import Query, digest, evaluation_catalog, prepare
from .evaluation import bm25, bootstrap, evaluate, summary


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def benchmark(args: argparse.Namespace) -> None:
    start = time.perf_counter()
    catalog = read(args.data / "catalog.json")
    queries = [Query(**row) for row in read(args.data / "queries.json")]
    chosen = [q for q in queries if q.split == args.split]
    products = evaluation_catalog(catalog, queries, args.split)
    model_info = None
    gpu_bytes = 0
    embedding_rate = None
    if args.method == "dense":
        import torch
        from sentence_transformers import SentenceTransformer

        from .dense import dense_ranker

        cfg = tomllib.loads(args.config.read_text())["model"]
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if args.model:
            model_info = {"export_manifest": fingerprint(args.model)}
            model = SentenceTransformer(
                str(args.model), device=args.device, local_files_only=True
            )
        else:
            model_info = cfg
            model = SentenceTransformer(
                cfg["id"],
                revision=cfg["revision"],
                device=args.device,
                model_kwargs={"use_safetensors": True},
            )
            model.max_seq_length = cfg["max_length"]
        build = time.perf_counter()

        def factory(products: dict):
            return dense_ranker(model, products)

    else:
        build = time.perf_counter()
        factory = bm25
    rankers = {locale: factory(items) for locale, items in products.items()}
    build_seconds = time.perf_counter() - build
    if args.method == "dense":
        embedding_rate = sum(map(len, products.values())) / build_seconds
    retrieve = time.perf_counter()
    per_query = evaluate(chosen, rankers)
    if args.method == "dense" and args.device == "cuda":
        gpu_bytes = torch.cuda.max_memory_allocated()
    retrieval_seconds = time.perf_counter() - retrieve
    result = {
        "protocol": read(args.data / "audit.json")["protocol"],
        "data": {
            name: digest(args.data / f"{name}.json")
            for name in ("catalog", "queries", "audit")
        },
        "config_sha256": digest(args.config),
        "split": args.split,
        "method": args.method,
        "model": model_info,
        "device": args.device,
        "metrics": summary(per_query),
        "per_query": per_query,
        "timing": {
            "total_s": time.perf_counter() - start,
            "build_s": build_seconds,
            "retrieve_s": retrieval_seconds,
            "queries_per_s": len(chosen) / retrieval_seconds,
            "catalog_embeddings_per_s": embedding_rate,
        },
        "memory": {
            "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "gpu_peak_allocated_bytes": gpu_bytes,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command", required=True)
    spec = {
        "prepare": ("raw", "output"),
        "evaluate": ("data", "output"),
        "compare": ("reference", "candidate"),
        "train": ("data", "run"),
        "pack": ("source", "archive"),
        "restore": ("archive", "target"),
        "index": ("model", "data", "output"),
        "export-checkpoint": ("checkpoint", "output"),
        "serve": ("bundle",),
        "report": ("output",),
    }
    commands = {name: sub.add_parser(name) for name in spec}
    for name, paths in spec.items():
        for path in paths:
            commands[name].add_argument(path, type=Path)
    for name in ("train", "evaluate"):
        cmd = commands[name]
        cmd.add_argument(
            "--config", type=Path, default=Path("configs/experiments.toml")
        )
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cmd = commands["evaluate"]
    cmd.add_argument("--method", choices=("bm25", "dense"), required=True)
    cmd.add_argument("--split", choices=("validation", "test"), default="validation")
    cmd.add_argument("--model", type=Path)
    cmd = commands["train"]
    cmd.add_argument("--experiment", required=True)
    cmd.add_argument("--seed", type=int, default=17)
    cmd.add_argument("--max-seconds", type=float)
    cmd.add_argument("--max-steps", type=int)
    cmd.add_argument("--resume", action="store_true")
    commands["report"].add_argument("--scores", type=Path, nargs="+", required=True)
    commands["report"].add_argument("--logs", type=Path, nargs="*", default=[])
    return root


def main() -> None:
    args = parser().parse_args()
    match args.command:
        case "prepare":
            print(json.dumps(prepare(args.raw, args.output), indent=2))
        case "evaluate":
            benchmark(args)
        case "compare":
            reference, candidate = read(args.reference), read(args.candidate)
            if any(
                reference[key] != candidate[key]
                for key in ("protocol", "data", "split")
            ):
                raise ValueError("Different evaluation protocols or inputs")
            print(
                json.dumps(
                    bootstrap(reference["per_query"], candidate["per_query"]), indent=2
                )
            )
        case "train":
            from .training import train

            train(
                args.data,
                args.config,
                args.run,
                args.experiment,
                args.seed,
                args.device,
                args.max_seconds,
                args.resume,
                args.max_steps,
            )
        case "pack":
            pack(args.source, args.archive)
        case "restore":
            restore(args.archive, args.target)
        case "export-checkpoint":
            from .training import export_checkpoint

            export_checkpoint(args.checkpoint, args.output)
        case "index":
            from .service import build

            build(args.model, read(args.data / "catalog.json"), args.output)
        case "report":
            from .report import report

            report(args.output, args.scores, args.logs)
        case "serve":
            import uvicorn

            from .service import app

            uvicorn.run(app(args.bundle), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
