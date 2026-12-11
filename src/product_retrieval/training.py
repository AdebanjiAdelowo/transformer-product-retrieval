"""Single-device reproducible contrastive training with resumable optimizer steps."""

import json
import math
import os
import random
import sys
import time
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import batch_to_device
from torch.nn import functional as F

from .data import Query, digest, evaluation_catalog, normalized, stable_hash
from .dense import dense_ranker
from .evaluation import bm25, evaluate, summary


def examples(queries: list[Query], catalog: dict, mode: str) -> list:
    rows = []
    for query in queries:
        products = catalog[query.locale]
        positives = sorted(key for key, label in query.labels.items() if label == "E")
        blocked = {
            normalized(products[key])
            for key, label in query.labels.items()
            if label != "I"
        }
        negatives = sorted(
            key
            for key, label in query.labels.items()
            if label == "I" and normalized(products[key]) not in blocked
        )
        if mode == "hard" and negatives:
            order = bm25({key: products[key] for key in negatives})(
                [query.text], len(negatives)
            )[0]
            negatives = order[:1]
        if mode == "in_batch":
            negatives = []
        rows.extend(
            (query, products[key], blocked, [products[n] for n in negatives])
            for key in positives
        )
    return rows


def contrastive(
    model: SentenceTransformer,
    rows: list,
    rng: random.Random,
    temperature: float,
    device: str,
) -> torch.Tensor:
    queries = [row[0].text for row in rows]
    texts = [row[1] for row in rows]
    candidates = [(row[0].locale, normalized(row[1])) for row in rows]
    for query, _, _, negatives in rows:
        if negatives:
            text = rng.choice(negatives)
            texts.append(text)
            candidates.append((query.locale, normalized(text)))

    def encode(strings: list[str]) -> torch.Tensor:
        features = batch_to_device(model.preprocess(strings), device)
        return F.normalize(model(features)["sentence_embedding"].float(), dim=-1)

    blocked = [
        [
            j != i and (locale != query.locale or text in positive)
            for j, (locale, text) in enumerate(candidates)
        ]
        for i, (query, _, positive, _) in enumerate(rows)
    ]
    scores = (encode(queries) @ encode(texts).T).float() / temperature
    scores = scores.masked_fill(torch.tensor(blocked, device=device), -torch.inf)
    return F.cross_entropy(scores, torch.arange(len(rows), device=device))


def train(
    data: Path,
    config: Path,
    run: Path,
    experiment: str,
    seed: int,
    device: str,
    max_seconds: float | None = None,
    resume: bool = False,
    max_steps: int | None = None,
) -> None:
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    started = time.monotonic()
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.reset_peak_memory_stats()
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    cfg = tomllib.loads(config.read_text())
    spec, settings = cfg["experiment"][experiment], cfg["training"]
    hashes = {
        name: digest(data / f"{name}.json") for name in ("catalog", "queries", "audit")
    }
    identity = {
        "experiment": experiment,
        "seed": seed,
        "data": hashes,
        "config_sha256": digest(config),
        "model": cfg["model"],
        "device": device,
        "torch": str(torch.__version__),
        "python": sys.version.split()[0],
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    run.mkdir(parents=True, exist_ok=resume)
    checkpoint = run / "latest.pt"
    catalog = json.loads((data / "catalog.json").read_text())
    queries = [
        Query(**row)
        for row in json.loads((data / "queries.json").read_text())
        if row["split"] != "test"
    ]
    training = [
        q
        for q in queries
        if q.split == "train"
        and q.locale in spec["locales"]
        and stable_hash(f"ablation-v1:{q.text}") / 2**64 < spec["fraction"]
    ]
    validation = [q for q in queries if q.split == "validation"]
    rows = examples(training, catalog, spec["negative"])
    if not rows or not validation:
        raise ValueError(
            "Nonempty training examples and validation queries are required"
        )
    model = SentenceTransformer(
        cfg["model"]["id"],
        revision=cfg["model"]["revision"],
        device=device,
        model_kwargs={"use_safetensors": True},
    )
    model.max_seq_length = cfg["model"]["max_length"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    group_size = settings["batch_size"] * settings["accumulation"]
    steps = math.ceil(len(rows) / group_size)
    total = steps * settings["epochs"]
    warmup = max(1, int(total * settings["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / warmup, (total - step) / max(1, total - warmup)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    epoch, offset, best, stale, elapsed = 0, 0, -1.0, 0, 0.0
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint identity differs from requested training")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        epoch, offset, best, stale, elapsed = state["progress"]

    def log(**event: object) -> None:
        with (run / "events.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    event
                    | {
                        "elapsed_s": elapsed + time.monotonic() - started,
                        "cpu_rss_bytes": psutil.Process().memory_info().rss,
                        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()
                        if device == "cuda"
                        else 0,
                    }
                )
                + "\n"
            )

    def snapshot() -> None:
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(
            {
                "identity": identity,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "progress": (
                    epoch,
                    offset,
                    best,
                    stale,
                    elapsed + time.monotonic() - started,
                ),
            },
            tmp,
        )
        tmp.replace(checkpoint)

    (run / "identity.json").write_text(json.dumps(identity, indent=2))
    log(
        event="start",
        epochs=settings["epochs"],
        steps_per_epoch=steps,
        training_pairs=len(rows),
        resumed=resume,
    )
    validation_products = evaluation_catalog(catalog, queries, "validation")
    completed_steps = 0
    while epoch < settings["epochs"] and stale < settings["patience"]:
        order = list(range(len(rows)))
        random.Random(f"{seed}:{epoch}").shuffle(order)
        model.train()
        for step in range(offset, steps):
            if max_seconds is not None and time.monotonic() - started >= max_seconds:
                snapshot()
                log(event="paused", epoch=epoch, step=offset)
                return
            group = order[step * group_size : (step + 1) * group_size]
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            rng = random.Random(f"{seed}:{epoch}:{step}")
            for start in range(0, len(group), settings["batch_size"]):
                batch = [
                    rows[index]
                    for index in group[start : start + settings["batch_size"]]
                ]
                with torch.autocast(
                    device, dtype=torch.float16, enabled=device == "cuda"
                ):
                    loss = contrastive(
                        model, batch, rng, settings["temperature"], device
                    )
                weight = len(batch) / len(group)
                scaler.scale(loss * weight).backward()
                loss_value += loss.detach().item() * weight
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            completed_steps += 1
            offset = step + 1
            log(event="step", epoch=epoch, step=offset, loss=loss_value)
            if max_steps is not None and completed_steps >= max_steps:
                snapshot()
                log(event="paused", epoch=epoch, step=offset)
                return
            if offset % 100 == 0:
                snapshot()

        if max_seconds is not None and time.monotonic() - started >= max_seconds:
            snapshot()
            log(event="paused", epoch=epoch, step=offset)
            return
        model.eval()
        validation_started = time.monotonic()
        rankers = {
            locale: dense_ranker(model, products)
            for locale, products in validation_products.items()
        }
        scores = summary(evaluate(validation, rankers))
        value = scores["all"]["ndcg@10"]
        log(
            event="validation",
            epoch=epoch,
            metrics=scores,
            validation_s=time.monotonic() - validation_started,
        )
        if value > best:
            best, stale = value, 0
            export = run / f"model-epoch-{epoch}"
            model.save_pretrained(str(export), safe_serialization=True)
            (run / "best.json").write_text(
                json.dumps({"model": export.name, "ndcg@10": best})
            )
        else:
            stale += 1
        epoch += 1
        offset = 0
        snapshot()
    log(event="complete", epoch=epoch, best_ndcg=best)


def export_checkpoint(checkpoint: Path, output: Path) -> None:
    """Export a trusted optimizer checkpoint for CPU inference."""
    if output.exists():
        raise FileExistsError(output)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = state["identity"]
    spec = identity["model"]
    model = SentenceTransformer(
        spec["id"],
        revision=spec["revision"],
        device="cpu",
        model_kwargs={"use_safetensors": True},
    )
    model.max_seq_length = spec["max_length"]
    model.load_state_dict(state["model"])
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "model"
        model.save_pretrained(str(staged), safe_serialization=True)
        epoch, step, best, _, elapsed = state["progress"]
        metadata = {
            "checkpoint_sha256": digest(checkpoint),
            "identity": identity,
            "epoch": epoch,
            "step_in_epoch": step,
            "elapsed_s": elapsed,
            "best_validation_ndcg": best if best >= 0 else None,
        }
        (staged / "export.json").write_text(json.dumps(metadata, indent=2))
        staged.rename(output)
