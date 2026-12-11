"""Verify recovered pilot state and estimate GPU-hours from observed timings."""

import argparse
import json
import statistics
from pathlib import Path

import torch


def checkpoint(path: Path) -> dict:
    return torch.load(path / "latest.pt", weights_only=True, map_location="cpu")


def equal(left: object, right: object) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("recovered", type=Path)
    parser.add_argument("--validation-seconds", type=float)
    parser.add_argument("--candidate-runs", type=int)
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--pilot-gpu-hours", type=float)
    args = parser.parse_args()
    estimate_inputs = (
        args.validation_seconds,
        args.candidate_runs,
        args.pilot_gpu_hours,
    )
    estimate = any(value is not None for value in estimate_inputs)
    if estimate and (
        any(value is None or value <= 0 for value in estimate_inputs)
        or args.gpu_count <= 0
    ):
        parser.error(
            "Estimates require positive overhead, run count, and pilot GPU-hours"
        )

    before, after = checkpoint(args.control), checkpoint(args.recovered)
    keys = (
        "identity",
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "torch_rng",
        "cuda_rng",
    )
    mismatches = [key for key in keys if not equal(before[key], after[key])]
    if before["progress"][:4] != after["progress"][:4]:
        mismatches.append("progress")
    if mismatches:
        raise SystemExit(f"Recovery mismatch in {', '.join(mismatches)}")
    rows = [
        json.loads(line)
        for line in (args.control / "events.jsonl").read_text().splitlines()
    ]
    start = next(row for row in rows if row["event"] == "start")
    elapsed = [row["elapsed_s"] for row in rows if row["event"] == "step"]
    if len(elapsed) < 11:
        raise SystemExit(
            "Record at least 11 optimizer steps for a post-warmup estimate"
        )
    seconds_per_step = statistics.median(
        second - first for first, second in zip(elapsed[5:-1], elapsed[6:], strict=True)
    )
    evidence = {
        "recovery": "matched",
        "step_seconds_median": seconds_per_step,
        "training_pairs": start["training_pairs"],
        "epochs": start["epochs"],
        "steps_per_epoch": start["steps_per_epoch"],
        "peak_cuda_allocated_bytes": max(
            row["gpu_peak_allocated_bytes"] for row in rows
        ),
    }
    if estimate:
        per_run = start["elapsed_s"] + start["epochs"] * (
            seconds_per_step * start["steps_per_epoch"] + args.validation_seconds
        )
        # Contingency covers checkpoint serialization, transfer and step-time variation.
        proposed = (
            args.pilot_gpu_hours
            + per_run * args.candidate_runs * args.gpu_count * 1.25 / 3600
        )
        evidence.update(
            validation_seconds=args.validation_seconds,
            estimated_gpu_hours_with_pilot_and_contingency=proposed,
            within_8_gpu_hours=proposed <= 8,
        )
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
