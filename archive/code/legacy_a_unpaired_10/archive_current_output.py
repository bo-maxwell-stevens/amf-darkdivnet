#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config


ARCHIVE_DIR = config.REPO_ROOT / "results" / "archive_10_splits_unpaired"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*args: str) -> str:
    completed = subprocess.run(["git", *args], cwd=config.REPO_ROOT, text=True, capture_output=True, check=True)
    return completed.stdout.strip()


def main() -> None:
    source = config.OUTPUT_ROOT.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Current output tree does not exist: {source}")
    if ARCHIVE_DIR.exists():
        raise FileExistsError(f"Archive already exists and will not be overwritten: {ARCHIVE_DIR}")
    ARCHIVE_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, ARCHIVE_DIR)
    shutil.copytree(config.FINAL_FIGURES_ROOT, ARCHIVE_DIR / "final_figures")
    config_snapshot = ARCHIVE_DIR / "config_snapshot.json"
    shutil.copy2(config.CONFIG_PATH, config_snapshot)
    checksums = {
        str(path.relative_to(ARCHIVE_DIR)): _sha256(path)
        for path in sorted(ARCHIVE_DIR.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "source": str(source),
        "final_figures_source": str(config.FINAL_FIGURES_ROOT),
        "git_commit": _git_value("rev-parse", "HEAD"),
        "git_status_porcelain": _git_value("status", "--porcelain"),
        "config_source_path": str(config.CONFIG_PATH),
        "config_snapshot": config_snapshot.name,
        "config_sha256": _sha256(config_snapshot),
        "file_checksums_sha256": checksums,
    }
    (ARCHIVE_DIR / "archive_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Archived {source} to {ARCHIVE_DIR}")


if __name__ == "__main__":
    main()
