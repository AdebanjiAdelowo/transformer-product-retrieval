"""Stage the private full-training kernel from the committed source revision."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = ("pyproject.toml", "uv.lock", "src", "configs")


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def fill(script: str, name: str, default: object, value: object) -> str:
    placeholder = f"\n{name} = {json.dumps(default)}\n"
    if script.count(placeholder) != 1:
        raise ValueError(f"Expected one {name} placeholder")
    return script.replace(placeholder, f"\n{name} = {json.dumps(value)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--experiments", nargs=2, default=["E1", "E2"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit-seconds", type=int, default=3300)
    args = parser.parse_args()
    revision = git("rev-parse", "HEAD").decode().strip()
    archive = git("archive", "--format=zip", revision, *SOURCE_PATHS)
    script = git("show", f"{revision}:scripts/kaggle_full.py").decode()
    script = fill(script, "SOURCE", "", base64.b64encode(archive).decode())
    script = fill(script, "REVISION", "", revision)
    script = fill(script, "SEED", 17, args.seed)
    script = fill(script, "EXPERIMENTS", ["E1", "E2"], args.experiments)
    script = fill(script, "LIMIT_SECONDS", 3300, args.limit_seconds)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "full.py").write_text(script)
    label = " ".join(args.experiments).replace("_", " ")
    label = "" if args.experiments == ["E1", "E2"] else f"{label} "
    title = f"ESCI Retrieval Full {label}Seed{args.seed}"
    (args.output / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{args.owner}/{title.lower().replace(' ', '-')}",
                "title": title,
                "code_file": "full.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": [f"{args.owner}/esci-retrieval-pilot-inputs"],
                "kernel_sources": [],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
