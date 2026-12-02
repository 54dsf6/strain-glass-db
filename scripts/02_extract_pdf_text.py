#!/usr/bin/env python3
"""Pre-extract page-indexed text and physics keyword hits from local Zotero PDFs.

Outputs gitignored JSON files to data/interim/pdf_text/<zotero_key>.json so
manual or agent-assisted extraction can cite exact page numbers and verbatim quotes.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SIGNAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "vogel_fulcher": re.compile(r"vogel[\s\-–]+fulcher|τ\s*=\s*τ|ω\s*=\s*ω", re.IGNORECASE),
    "T0_Tg": re.compile(r"\bT[_\s]?0\s*[=≈~]|\bT[_\s]?g\s*[=≈~]|freezing\s+temperature", re.IGNORECASE),
    "Ms_Mf": re.compile(r"\bM[_\s]?[sf]\s*[=≈~]|martensitic\s+(?:start|transformation)\s+temperature", re.IGNORECASE),
    "xc_critical": re.compile(r"\bx[_\s]?c\s*[=≈~]|critical\s+(?:defect|dopant|doping)?\s*concentration", re.IGNORECASE),
    "elastocaloric": re.compile(r"elastocaloric|ΔT[_\s]?(?:ad)?|adiabatic\s+temperature\s+change|temperature\s+window", re.IGNORECASE),
    "hysteresis": re.compile(r"hysteresis|recoverable\s+strain|superelastic", re.IGNORECASE),
    "tables": re.compile(r"\bTable\s+\d+\b", re.IGNORECASE),
}


def extract_single_pdf(pdf_path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    doc = pymupdf.open(pdf_path)
    pages: list[dict[str, Any]] = []
    hits_by_signal: dict[str, list[dict[str, Any]]] = {k: [] for k in SIGNAL_PATTERNS}

    for page_idx in range(len(doc)):
        text = doc[page_idx].get_text("text")
        page_num = page_idx + 1
        pages.append({"page": page_num, "char_count": len(text), "text": text})
        for sig_name, pat in SIGNAL_PATTERNS.items():
            for m in pat.finditer(text):
                start = max(0, m.start() - 100)
                end = min(len(text), m.end() + 140)
                snippet = " ".join(text[start:end].split())
                if len(hits_by_signal[sig_name]) < 15:
                    hits_by_signal[sig_name].append({"page": page_num, "snippet": snippet})
    doc.close()

    return {
        "source_id": meta["source_id"],
        "zotero_key": meta["zotero_key"],
        "doi": meta["doi"],
        "first_author": meta["first_author"],
        "year": int(meta["year"]),
        "title": meta["title"],
        "alloy_family_hint": meta["alloy_family_hint"],
        "priority_tier": int(meta["priority_tier"]),
        "pdf_path": str(pdf_path),
        "num_pages": len(pages),
        "signal_counts": {k: len(v) for k, v in hits_by_signal.items()},
        "signal_hits": hits_by_signal,
        "pages": pages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract page-indexed text from local Zotero PDFs.")
    parser.add_argument("--tier", type=int, default=None, help="Filter by priority tier (1, 2, 3, or 4)")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of PDFs to extract")
    parser.add_argument("--keys", nargs="*", default=None, help="Specific Zotero keys to extract")
    parser.add_argument("--force", action="store_true", help="Overwrite already extracted JSON files")
    args = parser.parse_args()

    catalog_path = PROJECT_ROOT / "data" / "raw" / "zotero_catalog.csv"
    if not catalog_path.exists():
        raise FileNotFoundError(f"Run scripts/01_ingest_zotero.py first; missing {catalog_path}")

    df = pd.read_csv(catalog_path)
    df = df[df["has_local_pdf"] == True].copy()  # noqa: E712

    if args.keys:
        df = df[df["zotero_key"].isin(args.keys)]
    if args.tier is not None:
        df = df[df["priority_tier"] == args.tier]

    df = df.sort_values(["priority_tier", "alloy_family_hint", "year"], ascending=[True, True, False])
    if args.limit is not None:
        df = df.head(args.limit)

    out_dir = PROJECT_ROOT / "data" / "interim" / "pdf_text"
    out_dir.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped = 0
    failed: list[str] = []

    for _, row in df.iterrows():
        key = str(row["zotero_key"])
        out_path = out_dir / f"{key}.json"
        if out_path.exists() and not args.force:
            skipped += 1
            continue
        pdf_path = Path(str(row["pdf_path"]))
        if not pdf_path.exists():
            failed.append(f"{key}: missing file {pdf_path}")
            continue
        try:
            payload = extract_single_pdf(pdf_path, row.to_dict())
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            extracted += 1
        except Exception as exc:
            failed.append(f"{key}: {exc}")

    print(
        json.dumps(
            {
                "selected": len(df),
                "extracted": extracted,
                "skipped_existing": skipped,
                "failed": failed,
                "output_dir": str(out_dir),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
