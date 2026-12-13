import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from product_retrieval.bundle import pack

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_full.py"
spec = importlib.util.spec_from_file_location("kaggle_full", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize("final", ["complete", "paused"])
def test_collect_keeps_checkpoint_only_when_unfinished(
    tmp_path: Path, final: str
) -> None:
    run, output = tmp_path / "run", tmp_path / "output"
    for epoch in (0, 1):
        (run / f"model-epoch-{epoch}").mkdir(parents=True)
        (run / f"model-epoch-{epoch}" / "weights").write_text(str(epoch))
    (run / "best.json").write_text(json.dumps({"model": "model-epoch-1"}))
    (run / "identity.json").write_text("{}")
    (run / "latest.pt").write_text("state")
    (run / "events.jsonl").write_text(
        json.dumps({"event": "start"}) + "\n" + json.dumps({"event": final}) + "\n"
    )
    result = runner.collect(run, output)
    assert result["complete"] == (final == "complete")
    assert (output / "latest.pt").exists() == (final == "paused")
    assert (output / "model-epoch-1" / "weights").read_text() == "1"
    assert not (output / "model-epoch-0").exists()


def test_verified_data_rejects_changed_file(tmp_path: Path) -> None:
    checksums = {}
    for name in ("audit.json", "catalog.json", "queries.json"):
        (tmp_path / name).write_text("{}")
        checksums[name] = runner.sha256(tmp_path / name)
    (tmp_path / "_sha256.json").write_text(json.dumps(checksums))
    assert runner.verified_data(tmp_path) == tmp_path
    (tmp_path / "catalog.json").write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        runner.verified_data(tmp_path)


def test_workspace_is_deleted_after_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner.tempfile, "tempdir", str(tmp_path))
    with runner.workspace() as project:
        (project / "runs").mkdir()
        (project / "runs" / "latest.pt").write_text("state")
    assert not project.exists()


@pytest.mark.parametrize("error", [ValueError, SystemExit, KeyboardInterrupt])
def test_workspace_is_kept_and_reported_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[BaseException],
) -> None:
    monkeypatch.setattr(runner.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(error):
        with runner.workspace() as project:
            (project / "latest.pt").write_text("state")
            raise error
    assert (project / "latest.pt").read_text() == "state"
    assert f"kept {project}" in capsys.readouterr().out


def test_verify_archive_rejects_changed_member(tmp_path: Path) -> None:
    source, archive = tmp_path / "source", tmp_path / "good.zip"
    source.mkdir()
    (source / "weights").write_text("original")
    pack(source, archive)
    runner.verify_archive(archive)
    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(archive) as good, zipfile.ZipFile(changed, "w") as bad:
        bad.writestr("_sha256.json", good.read("_sha256.json"))
        bad.writestr("weights", "changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        runner.verify_archive(changed)
