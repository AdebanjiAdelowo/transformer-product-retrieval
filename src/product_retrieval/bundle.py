"""Portable, checksummed artifact archives for trusted checkpoints."""

import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .data import digest

MANIFEST = "_sha256.json"


def fingerprint(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def pack(source: Path, archive: Path) -> None:
    if not source.is_dir() or source.resolve() in archive.resolve().parents:
        raise ValueError("Archive must be outside an existing source directory")
    if (source / MANIFEST).exists():
        raise ValueError("Reserved manifest filename")
    files = sorted(path for path in source.rglob("*") if path.is_file())
    if not files or any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("Expected a nonempty source without symbolic links")
    if archive.exists():
        raise FileExistsError(archive)
    with TemporaryDirectory(dir=archive.parent) as temp:
        staged = Path(temp) / "bundle.zip"
        with ZipFile(staged, "w", ZIP_DEFLATED, compresslevel=1) as zipped:
            checksums = {}
            for path in files:
                name = path.relative_to(source).as_posix()
                checksums[name] = digest(path)
                zipped.write(path, name)
            zipped.writestr(MANIFEST, json.dumps(checksums, sort_keys=True))
        archive.hardlink_to(staged)


def restore(archive: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp, ZipFile(archive) as zipped:
        names = zipped.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive members")
        for name in names:
            path = PurePosixPath(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != name
                or "\\" in name
            ):
                raise ValueError(f"Unsafe archive path: {name}")
        checksums = json.loads(zipped.read(MANIFEST))
        if set(checksums) != set(names) - {MANIFEST} or not checksums:
            raise ValueError("Archive manifest does not match contents")
        staged = Path(temp) / "restored"
        for name, checksum in checksums.items():
            extracted = Path(zipped.extract(name, staged))
            if digest(extracted) != checksum:
                raise ValueError(f"Checksum mismatch: {name}")
        staged.rename(target)
