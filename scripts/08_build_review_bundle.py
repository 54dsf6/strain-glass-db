#!/usr/bin/env python3
"""Assemble a clean, self-contained, privacy-audited review bundle for independent agent/peer audit.

Excludes copyrighted PDF text caches (data/interim/), local Zotero paths (zotero_catalog.csv,
extraction_queue.json, HANDOFF.md), .venv/, .git/, and Python caches.

Outputs under dist/:
- dist/strainglassdb_review_bundle_<date>/
- dist/strainglassdb_review_bundle_<date>.tar.gz
- dist/strainglassdb_review_bundle_<date>.zip
- dist/strainglassdb_review_bundle_<date>.sha256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INCLUDE_FILES = [
    "AUDIT_GUIDE.md",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    ".licenses/literature_search_openalex_LICENSE.txt",
    "docs/SCHEMA_AND_PROTOCOL.md",
    "docs/EXTRACTION_SOP.md",
    "docs/BLIND_DMA_PROTOCOL.md",
    "data/raw/external_supplement_shortlist.csv",
    "data/raw/external_supplement_shortlist.md",
    "data/raw/gap_audit.md",
    "tests/test_pipeline.py",
]

INCLUDE_DIRS = [
    "src/strainglassdb",
    "scripts",
    "data/curated",
    "data/processed",
    "results",
]

FORBIDDEN_SUBSTRINGS = [s for s in ["/Users/", os.environ.get("USER", "")] if s]
TEXT_SUFFIXES = {".md", ".py", ".csv", ".json", ".toml", ".txt", ".sha256", ".yml", ".yaml"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_skip(rel_path: Path) -> bool:
    parts = set(rel_path.parts)
    if "__pycache__" in parts or ".pytest_cache" in parts or ".git" in parts:
        return True
    if rel_path.name in {".DS_Store", "smoke_test_report.json"} or (
        rel_path.name.startswith("codex_") and rel_path.name.endswith(".md")
    ):
        return True
    if rel_path.suffix in {".pyc", ".pyo"}:
        return True
    return False


def build_bundle(tag: str) -> dict[str, object]:
    dist_dir = PROJECT_ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = f"strainglassdb_review_bundle_{tag}"
    stage_dir = dist_dir / bundle_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []

    for rel_str in INCLUDE_FILES:
        src = PROJECT_ROOT / rel_str
        if src.exists():
            dst = stage_dir / rel_str
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(Path(rel_str))

    for dir_str in INCLUDE_DIRS:
        src_dir = PROJECT_ROOT / dir_str
        if not src_dir.exists():
            continue
        for src in sorted(src_dir.rglob("*")):
            if src.is_dir():
                continue
            rel = src.relative_to(PROJECT_ROOT)
            if _should_skip(rel):
                continue
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)

    # Privacy hygiene check: ensure zero personal local paths leaked into any text file
    leaks: list[str] = []
    for rel in copied:
        p = stage_dir / rel
        if p.suffix.lower() in TEXT_SUFFIXES:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            # Ignore self-reference inside 08_build_review_bundle.py's FORBIDDEN_SUBSTRINGS constant
            if rel.as_posix() == "scripts/08_build_review_bundle.py":
                continue
            for bad in FORBIDDEN_SUBSTRINGS:
                if bad in txt:
                    leaks.append(f"{rel.as_posix()} contains {bad!r}")
    if leaks:
        raise RuntimeError(f"Privacy hygiene check failed:\n  " + "\n  ".join(leaks))

    # Write MANIFEST.sha256 inside bundle
    manifest_lines = []
    for rel in sorted(copied, key=lambda r: r.as_posix()):
        digest = _sha256_file(stage_dir / rel)
        manifest_lines.append(f"{digest}  {rel.as_posix()}")
    manifest_path = stage_dir / "MANIFEST.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # Build .tar.gz and .zip archives
    tar_path = dist_dir / f"{bundle_name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stage_dir, arcname=bundle_name)

    zip_path = dist_dir / f"{bundle_name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(stage_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"{bundle_name}/{file_path.relative_to(stage_dir).as_posix()}")

    # Archive-level SHA-256 file
    seal_path = dist_dir / f"{bundle_name}.sha256"
    tar_hash = _sha256_file(tar_path)
    zip_hash = _sha256_file(zip_path)
    seal_path.write_text(
        f"{tar_hash}  {tar_path.name}\n{zip_hash}  {zip_path.name}\n",
        encoding="utf-8",
    )

    return {
        "bundle_dir": str(stage_dir),
        "tar_gz": str(tar_path),
        "tar_gz_size_MB": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "tar_gz_sha256": tar_hash,
        "zip": str(zip_path),
        "zip_size_MB": round(zip_path.stat().st_size / (1024 * 1024), 2),
        "zip_sha256": zip_hash,
        "archive_sha256_file": str(seal_path),
        "n_files_in_manifest": len(manifest_lines),
        "privacy_leaks": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a clean StrainGlassDB review bundle.")
    parser.add_argument("--tag", type=str, default=datetime.now().strftime("%Y-%m-%d"))
    args = parser.parse_args()
    summary = build_bundle(args.tag)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
