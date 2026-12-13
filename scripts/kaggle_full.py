"""Train two experiments concurrently, one per T4, inside a single capped Kaggle session.

The staging script fills SOURCE and REVISION from a committed source snapshot.
Training pauses early enough to leave time for a final validation pass and export.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SOURCE = ""
REVISION = ""
SEED = 17
EXPERIMENTS = ["E1", "E2"]
LIMIT_SECONDS = 3300
# Reserve for a validation pass that starts just before the training limit, plus export.
RESERVE_SECONDS = 720


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_data(root: Path) -> Path:
    manifests = list(root.rglob("_sha256.json"))
    if len(manifests) != 1:
        raise ValueError(f"Expected one prepared manifest; found {len(manifests)}")
    prepared = manifests[0].parent
    checksums = json.loads(manifests[0].read_text())
    if set(checksums) != {"audit.json", "catalog.json", "queries.json"}:
        raise ValueError("Unexpected prepared dataset manifest")
    if any(sha256(prepared / name) != value for name, value in checksums.items()):
        raise ValueError("Mounted prepared dataset checksum mismatch")
    return prepared


def collect(run: Path, output: Path) -> dict:
    """Keep logs and the selected export; keep the checkpoint only if unfinished."""
    output.mkdir(parents=True)
    events = [
        json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()
    ]
    complete = events[-1]["event"] == "complete"
    for name in ("events.jsonl", "identity.json", "best.json"):
        if (run / name).exists():
            shutil.copy2(run / name, output / name)
    best = None
    if (run / "best.json").exists():
        best = json.loads((run / "best.json").read_text())
        shutil.copytree(run / best["model"], output / best["model"])
    if not complete and (run / "latest.pt").exists():
        shutil.copy2(run / "latest.pt", output / "latest.pt")
    return {"complete": complete, "last_event": events[-1], "best": best}


def verify_archive(path: Path) -> None:
    """Reread a packed archive and check every member against its manifest."""
    with zipfile.ZipFile(path) as archive:
        checksums = json.loads(archive.read("_sha256.json"))
        if not checksums or set(archive.namelist()) != {*checksums, "_sha256.json"}:
            raise ValueError(f"Archive manifest does not match contents: {path}")
        for name, expected in checksums.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Archive checksum mismatch: {path}: {name}")


@contextmanager
def workspace() -> Iterator[Path]:
    """Yield a temporary project folder, deleted only if the block succeeds."""
    project = Path(tempfile.mkdtemp(prefix="retrieval-full-"))
    # Printed up front so that the path is known even if the process is killed.
    print(f"Temporary project folder: {project}", flush=True)
    try:
        yield project
    except BaseException:
        print(f"Run did not finish; kept {project}", flush=True)
        raise
    try:
        shutil.rmtree(project)
    except OSError as error:
        print(f"Outputs are verified, but {project} remains: {error}", flush=True)
    else:
        print(f"Outputs are verified; deleted {project}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit-seconds", type=float, default=LIMIT_SECONDS)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    start = time.monotonic()
    data = verified_data(args.input).resolve()
    with workspace() as project:
        run_experiments(args, data, project, start)


def run_experiments(
    args: argparse.Namespace, data: Path, project: Path, start: float
) -> None:
    def remaining() -> float:
        return args.limit_seconds - (time.monotonic() - start)

    evidence = (args.output / "evidence").resolve()
    evidence.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCE))) as archive:
        archive.extractall(project)

    env = os.environ | {"OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}

    def command(*parts: str) -> None:
        subprocess.run(parts, cwd=project, env=env, check=True, timeout=remaining())

    uv = shutil.which("uv")
    if uv is None:
        bootstrap = project / ".uv-bootstrap"
        command(
            sys.executable, "-m", "pip", "install", "--target", str(bootstrap), "uv"
        )
        uv = str(bootstrap / "bin" / "uv")
    extras = ["--extra", "dense"]
    if args.device == "cuda":
        command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv")
        extras += ["--extra", "cuda"]
    command(uv, "sync", "--locked", *extras, "--no-dev", "--python", "3.12")
    run_python = (uv, "run", "--no-sync", "python")
    if args.device == "cuda":
        check = f"import torch; assert torch.cuda.device_count() >= {len(EXPERIMENTS)}"
        command(*run_python, "-c", check)

    train_limit = remaining() - RESERVE_SECONDS
    if train_limit <= 0:
        raise TimeoutError("No training time left after setup")
    processes = {}
    for index, experiment in enumerate(EXPERIMENTS):
        arguments = [
            *(str(data), str(project / "runs" / experiment)),
            *("--experiment", experiment, "--seed", str(SEED)),
            *("--device", args.device, "--max-seconds", str(train_limit)),
        ]
        if args.max_steps is not None:
            arguments += ["--max-steps", str(args.max_steps)]
        with (evidence / f"{experiment}.log").open("w") as log:
            processes[experiment] = subprocess.Popen(
                [*run_python, "-m", "product_retrieval", "train", *arguments],
                cwd=project,
                env=env | {"CUDA_VISIBLE_DEVICES": str(index)},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    results = {}
    for experiment, process in processes.items():
        try:
            code = process.wait(timeout=max(1, remaining() - 120))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, 9)
            process.wait()
            code = "deadline"
        run, output = project / "runs" / experiment, evidence / experiment
        outcome = {"exit": code, "complete": False}
        if (run / "events.jsonl").exists():
            outcome |= collect(run, output)
            archive_path = evidence / f"{experiment}.zip"
            command(
                *run_python,
                *("-m", "product_retrieval", "pack", str(output), str(archive_path)),
            )
            verify_archive(archive_path)
            outcome["archive_sha256"] = sha256(archive_path)
            for path in output.iterdir():
                if path.is_dir():
                    shutil.rmtree(path)
                elif path.name == "latest.pt":
                    path.unlink()
        results[experiment] = outcome
        print(experiment, json.dumps(outcome), flush=True)
    (evidence / "session.json").write_text(
        json.dumps(
            {
                "revision": REVISION,
                "seed": SEED,
                "train_limit_s": train_limit,
                "seconds": time.monotonic() - start,
                "results": results,
            },
            indent=2,
        )
    )
    failed = [
        name
        for name, result in results.items()
        if result["exit"] != 0 or "archive_sha256" not in result
    ]
    if failed:
        raise SystemExit(f"Training or export failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
