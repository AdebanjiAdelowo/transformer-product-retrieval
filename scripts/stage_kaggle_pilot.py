"""Stage a private two-session Kaggle pilot from a committed source revision."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from product_retrieval.bundle import pack
from product_retrieval.data import REVISION, Query, evaluation_catalog

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--esci-license", type=Path, required=True)
    parser.add_argument("--esci-notice", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads((args.data / "audit.json").read_text())
    if audit["dataset_revision"] != REVISION or audit["protocol"] != "catalog-v1":
        raise ValueError("Stage from the verified ESCI preparation output")

    folders = {
        name: args.output / name for name in ("input", "cut", "resume", "profile")
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for folder in folders.values():
        folder.mkdir()
    inputs = folders["input"].resolve()
    for title, source in (("LICENSE", args.esci_license), ("NOTICE", args.esci_notice)):
        (inputs / f"ESCI-{title}.txt").write_bytes(source.read_bytes())

    source_paths = ("pyproject.toml", "uv.lock", "src", "configs", "scripts")
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            "-o",
            str(inputs / "source.zip"),
            "HEAD",
            *source_paths,
        ],
        cwd=ROOT,
        check=True,
    )
    script = subprocess.check_output(
        ["git", "show", "HEAD:scripts/kaggle_pilot.py"], cwd=ROOT, text=True
    )
    queries = [
        Query(**row)
        for row in json.loads((args.data / "queries.json").read_text())
        if row["split"] != "test"
    ]
    catalog = evaluation_catalog(
        json.loads((args.data / "catalog.json").read_text()), queries, "validation"
    )
    with TemporaryDirectory(dir=args.output) as temp:
        path = Path(temp)
        write_json(path / "catalog.json", catalog)
        write_json(path / "queries.json", [vars(query) for query in queries])
        write_json(
            path / "audit.json",
            {
                "dataset_revision": REVISION,
                "protocol": "catalog-v1",
                "pilot_partition": "train and validation",
            },
        )
        pack(path, inputs / "prepared.zip")

    dataset = f"{args.owner}/esci-retrieval-pilot-inputs"
    cut_id = f"{args.owner}/esci-retrieval-pilot-cut"
    write_json(
        inputs / "dataset-metadata.json",
        {
            "title": "ESCI Retrieval Pilot Inputs",
            "id": dataset,
            "licenses": [{"name": "other"}],
            "description": (
                "Private project code and prepared train/validation inputs derived from the "
                f"Apache-2.0 Amazon ESCI Shopping Queries Dataset at {REVISION}."
            ),
        },
    )
    for phase in ("cut", "resume", "profile"):
        folder = folders[phase]
        title = f"ESCI Retrieval Pilot {phase.title()}"
        (folder / "pilot.py").write_text(
            script.replace('PHASE = "cut"', f'PHASE = "{phase}"')
        )
        write_json(
            folder / "kernel-metadata.json",
            {
                "id": f"{args.owner}/{title.lower().replace(' ', '-')}",
                "title": title,
                "code_file": "pilot.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": [dataset],
                "kernel_sources": [cut_id] if phase == "resume" else [],
            },
        )


if __name__ == "__main__":
    main()
