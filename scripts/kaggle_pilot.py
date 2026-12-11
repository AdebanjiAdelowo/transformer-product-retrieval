"""Run one phase of the bounded Kaggle T4 pilot.

The staged kernel specifies PHASE as "cut" or "resume". Run both phases with a
server-side platform cap since the T4 accelerator allocates two GPUs.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PHASE = "cut"
PROFILE_SOURCE: str | None = None
LIMIT_SECONDS = 240 if PHASE == "profile" else 390


def locate(filename: str) -> Path:
    matches = list(Path("/kaggle/input").rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"Expected one mounted {filename}; found {len(matches)}")
    return matches[0]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    start = time.monotonic()
    work = Path("/kaggle/working")
    project = Path(tempfile.mkdtemp(prefix="retrieval-pilot-"))
    outputs = work / "evidence"
    outputs.mkdir()
    source = locate("pyproject.toml").parent
    shutil.copytree(source, project, dirs_exist_ok=True)

    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
    }
    uv = shutil.which("uv")

    def command(*args: str) -> None:
        remaining = LIMIT_SECONDS - (time.monotonic() - start)
        if remaining <= 1:
            raise TimeoutError("Pilot phase deadline reached")
        subprocess.run(args, cwd=project, env=env, check=True, timeout=remaining)

    if uv is None:
        bootstrap = project / ".uv-bootstrap"
        command(
            sys.executable, "-m", "pip", "install", "--target", str(bootstrap), "uv"
        )
        uv = str(bootstrap / "bin" / "uv")

    def cli(*args: str) -> None:
        command(uv, "run", "--no-sync", "python", "-m", "product_retrieval", *args)

    command(
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"
    )
    command(
        uv,
        "sync",
        "--locked",
        "--extra",
        "dense",
        "--extra",
        "cuda",
        "--no-dev",
        "--python",
        "3.12",
    )
    command(
        uv,
        "run",
        "--no-sync",
        "python",
        "-c",
        "import torch; assert torch.cuda.get_device_capability() == (7, 5); print(torch.__version__)",
    )
    manifest = locate("_sha256.json")
    prepared = manifest.parent
    checksums = json.loads(manifest.read_text())
    if set(checksums) != {"audit.json", "catalog.json", "queries.json"}:
        raise ValueError("Unexpected prepared dataset manifest")
    if any(sha256(prepared / name) != checksum for name, checksum in checksums.items()):
        raise ValueError("Mounted prepared dataset checksum mismatch")
    data = str(prepared)
    if PHASE == "profile":
        profiler = project / "scripts" / "profile_validation.py"
        if PROFILE_SOURCE is not None:
            profiler.write_text(PROFILE_SOURCE)
        command(
            uv,
            "run",
            "--no-sync",
            "python",
            str(profiler),
            data,
            str(outputs / "validation-profile.json"),
        )
        return
    train = ("--experiment", "E2", "--seed", "17", "--device", "cuda")
    if PHASE == "cut":
        cut, control = str(project / "cut"), str(outputs / "control")
        cli("train", data, cut, *train, "--max-steps", "20")
        cli("pack", cut, str(outputs / "cut.zip"))
        (outputs / "cut.sha256").write_text(sha256(outputs / "cut.zip") + "\n")
        cli("train", data, control, *train, "--max-steps", "40")
    else:
        archive = locate("cut.zip")
        if sha256(archive) != locate("cut.sha256").read_text().strip():
            raise ValueError("Cross-session checksum mismatch")
        recovered = str(outputs / "recovered")
        control_checkpoint = archive.parent / "control"
        cli("restore", str(archive), recovered)
        cli("train", data, recovered, *train, "--resume", "--max-steps", "20")
        command(
            uv,
            "run",
            "--no-sync",
            "python",
            "scripts/pilot_evidence.py",
            str(control_checkpoint),
            recovered,
        )
        cli(
            "evaluate",
            data,
            str(outputs / "validation.json"),
            "--method",
            "dense",
            "--device",
            "cuda",
        )
    (outputs / "phase.json").write_text(
        json.dumps({"phase": PHASE, "seconds": time.monotonic() - start})
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Pilot stopped: {error}", file=sys.stderr, flush=True)
        raise
