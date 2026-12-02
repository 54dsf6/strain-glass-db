#!/usr/bin/env python3
"""Ingest local Zotero library into StrainGlassDB catalog, extraction queue, and gap audit.

Safely snapshots ~/Zotero/zotero.sqlite (+ WAL/SHM) to a temporary directory so a running
Zotero instance is never locked or modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from strainglassdb.schema import (
    ELASTOCALORIC_COLUMNS,
    SAMPLE_COLUMNS,
    SOURCE_COLUMNS,
    SYSTEM_XC_COLUMNS,
    normalize_doi,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_pdf_path(path_field: str | None, item_key: str, storage_dir: Path) -> Path | None:
    if not path_field:
        return None
    if path_field.startswith("storage:"):
        cand = storage_dir / item_key / path_field[len("storage:") :]
        if cand.exists():
            return cand
    elif path_field.startswith("attachments:"):
        cand = storage_dir / path_field[len("attachments:") :]
        if cand.exists():
            return cand
    else:
        p = Path(path_field).expanduser()
        if p.exists():
            return p
        cand = storage_dir / p.name
        if cand.exists():
            return cand
    # Fallback: search key folder for any PDF
    key_dir = storage_dir / item_key
    if key_dir.is_dir():
        for f in key_dir.iterdir():
            if f.suffix.lower() == ".pdf":
                return f
    return None


def classify_paper(title: str, abstract: str) -> dict[str, Any]:
    txt = f"{title} {abstract}".lower()
    t_low = title.lower()

    # 1. Paper type
    if any(k in t_low for k in ("review", "overview", "perspective", "progress in", "ferroic glasses")):
        paper_type = "review"
    else:
        sim_hits = any(
            k in txt
            for k in (
                "phase field",
                "phase-field",
                "molecular dynamics",
                "monte carlo",
                "spin model",
                "landau",
                "first-principles",
                "ab initio",
                "density functional",
                "atomistic",
                "simulation study",
                "modeling abnormal",
            )
        )
        exp_hits = any(
            k in txt
            for k in (
                "dma",
                "dynamic mechanical",
                "dsc",
                "xrd",
                "tem",
                "diffraction",
                "ingot",
                "arc-melt",
                "arc melt",
                "solution-treated",
                "solution treated",
                "quenched",
                "rolled",
                "experimental",
                "tensile",
                "compressive",
                "superelastic",
                "elastocaloric",
                "caloric",
            )
        )
        if sim_hits and exp_hits:
            paper_type = "mixed"
        elif sim_hits and not exp_hits:
            paper_type = "theory_sim"
        else:
            paper_type = "experimental"

    # 2. Alloy family: match TITLE first (avoids false positives from comparison alloys in abstract),
    #    then fall back to abstract only if title has no explicit alloy system.
    def _match_family(text: str) -> str | None:
        if re.search(r"perovskite|batio3|\bpzt\b|ferroelectric|bi1/2na1/2|manganite|polymer|relaxor\s+ceramic", text):
            return "Oxide/Non-Metallic"
        if re.search(r"\bti[-–\s]?\d*\.?\d*[-–\s]?pd|\bti50\(?pd|\bti–pd|\bti-pd", text):
            return "Ti-Pd-X"
        if re.search(r"\bni[-–\s]?\d*\.?\d*[-–\s]?fe[-–\s]?\d*\.?\d*[-–\s]?ga\b", text):
            return "Heusler-NiFeGa"
        if re.search(r"\bco[-–\s]?\d*\.?\d*[-–\s]?ni[-–\s]?\d*\.?\d*[-–\s]?ga\b", text):
            return "Heusler-CoNiGa"
        if re.search(
            r"heusler|\bni\d*\.?\d*[-–\s]?(?:co\d*\.?\d*[-–\s]?)?mn\d*\.?\d*[-–\s]?(?:in|sn|ga|sb|al|ti)\b|\bni[-–]co[-–]mn|\bni[-–]mn[-–](?:in|sn|ga|sb|al)|\bni2mnga",
            text,
        ):
            return "Heusler-NiMnX"
        if re.search(r"\bniti\w*|\bti[-–\s]?\d*\.?\d*[-–\s]?ni\b|\bti50[-–\s]?[−-]?x?ni|\bti4[0-9]\.?\d*ni|\bti[-–]zr[-–]ni|\bti[-–]ni", text):
            return "Ti-Ni-X"
        if re.search(
            r"\bti[-–\s]?\d*\.?\d*[-–\s]?(?:nb|zr|ta|mo|v|cr)(?:[-–\s]?(?:nb|zr|ta|mo|sn|al|o|cr|v|fe))*\b|gum metal|β-ti|beta-ti|β-type ti",
            text,
        ):
            return "Beta-Ti"
        if re.search(r"\bfe[-–\s]?\d*\.?\d*[-–\s]?pd\b|iron[-–]palladium|\bfe[-–]ni[-–]co|\bfe[-–]ga\b|\bfe[-–]pt\b", text):
            return "Fe-Pd"
        if re.search(r"\bcu[-–\s]?\d*\.?\d*[-–\s]?al\b", text):
            return "Cu-Al-X"
        if re.search(r"\bcu[-–\s]?\d*\.?\d*[-–\s]?zn\b", text):
            return "Cu-Zn-X"
        if re.search(r"\bau[-–\s]?\d*\.?\d*[-–\s]?cu|\bau7cu5al4|\bau[-–]cd\b", text):
            return "Au-Cu-Al"
        return None

    alloy_family = _match_family(t_low) or _match_family(abstract.lower()) or "Other-Metallic"

    # 3. Defect mechanism hint
    if any(k in txt for k in ("cold-rolled", "cold rolled", "cold work", "severe plastic", "dislocation", "swaging", "nanorolling")):
        mech = "cold_work_dislocation"
    elif any(k in txt for k in ("precipitat", "aging", "aged", "ti3ni4", "nanoprecipitate")):
        mech = "nanoprecipitate"
    elif any(k in txt for k in ("high entropy", "high-entropy", "multi-principal", "hea")):
        mech = "multicomponent_hea"
    else:
        mech = "point_defect"

    has_pd = any(k in txt for k in ("phase diagram", "crossover", "critical", "vogel", "t0", "freezing", "doped", "doping"))
    has_ece = any(k in txt for k in ("elastocaloric", "caloric", "refrigerat", "adiabatic", "cooling"))
    is_sg_related = any(k in txt for k in ("strain glass", "strain-glass", "ferroic glass", "nanodomain", "premartensitic", "elinvar", "shape memory"))

    return {
        "paper_type": paper_type,
        "alloy_family_hint": alloy_family,
        "defect_mechanism_hint": mech,
        "has_phase_diagram_hint": has_pd,
        "has_elastocaloric_hint": has_ece,
        "is_sg_related": is_sg_related,
    }


def assign_priority_tier(row: dict[str, Any]) -> int:
    if not row["is_sg_related"] or row["alloy_family_hint"] == "Oxide/Non-Metallic":
        return 4
    if row["paper_type"] == "theory_sim":
        return 4
    if row["paper_type"] == "review":
        return 3
    if not row["has_local_pdf"]:
        return 3
    # Experimental / mixed metallic with local PDF
    if row["defect_mechanism_hint"] == "point_defect" and (
        row["has_phase_diagram_hint"] or row["alloy_family_hint"] in ("Ti-Ni-X", "Ti-Pd-X", "Fe-Pd", "Heusler-NiMnX", "Heusler-NiFeGa", "Heusler-CoNiGa", "Cu-Al-X", "Au-Cu-Al")
    ):
        return 1
    return 2


def ingest_zotero(zotero_dir: Path, init_curated: bool = True) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="zotero_snap_"))
    try:
        for fn in ("zotero.sqlite", "zotero.sqlite-wal", "zotero.sqlite-shm"):
            src = zotero_dir / fn
            if src.exists():
                shutil.copy2(src, tmp / fn)

        conn = sqlite3.connect(tmp / "zotero.sqlite")
        cur = conn.cursor()
        storage_dir = (zotero_dir / "storage").resolve()

        # Map parentItemID -> PDF paths
        att_rows = cur.execute(
            """
            SELECT ia.parentItemID, ia.linkMode, ia.contentType, ia.path, i.key
            FROM itemAttachments ia
            JOIN items i ON ia.itemID = i.itemID
            WHERE ia.parentItemID IS NOT NULL
              AND ia.itemID NOT IN (SELECT itemID FROM deletedItems)
            """
        ).fetchall()

        pdf_map: dict[int, list[str]] = {}
        for pid, _lm, ctype, path_field, key in att_rows:
            if ctype == "application/pdf" or (path_field and path_field.lower().endswith(".pdf")):
                resolved = resolve_pdf_path(path_field, key, storage_dir)
                if resolved is not None:
                    pdf_map.setdefault(pid, []).append(str(resolved))

        # Fetch regular bibliographic items
        raw_items = cur.execute(
            """
            SELECT i.itemID, i.key, it.typeName,
              (SELECT v.value FROM itemData id JOIN fields f ON id.fieldID=f.fieldID JOIN itemDataValues v ON id.valueID=v.valueID WHERE id.itemID=i.itemID AND f.fieldName='title' LIMIT 1) as title,
              (SELECT v.value FROM itemData id JOIN fields f ON id.fieldID=f.fieldID JOIN itemDataValues v ON id.valueID=v.valueID WHERE id.itemID=i.itemID AND f.fieldName='date' LIMIT 1) as dt,
              (SELECT v.value FROM itemData id JOIN fields f ON id.fieldID=f.fieldID JOIN itemDataValues v ON id.valueID=v.valueID WHERE id.itemID=i.itemID AND f.fieldName='DOI' LIMIT 1) as doi,
              (SELECT v.value FROM itemData id JOIN fields f ON id.fieldID=f.fieldID JOIN itemDataValues v ON id.valueID=v.valueID WHERE id.itemID=i.itemID AND f.fieldName='publicationTitle' LIMIT 1) as journal,
              (SELECT v.value FROM itemData id JOIN fields f ON id.fieldID=f.fieldID JOIN itemDataValues v ON id.valueID=v.valueID WHERE id.itemID=i.itemID AND f.fieldName='abstractNote' LIMIT 1) as abstract,
              (SELECT c.lastName FROM itemCreators ic JOIN creators c ON ic.creatorID=c.creatorID WHERE ic.itemID=i.itemID ORDER BY ic.orderIndex ASC LIMIT 1) as first_author
            FROM items i
            JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
            WHERE it.typeName NOT IN ('attachment', 'note', 'annotation')
              AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
            ORDER BY i.itemID ASC
            """
        ).fetchall()
        conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    catalog_rows: list[dict[str, Any]] = []
    for idx, (iid, key, tname, title, dt, doi, journal, abstract, first_author) in enumerate(raw_items, start=1):
        title = (title or "").strip()
        abstract = (abstract or "").strip()
        year_m = re.search(r"(19|20)\d{2}", dt or "")
        year = int(year_m.group(0)) if year_m else 0
        doi_clean = normalize_doi(doi) if doi else ""
        pdfs = pdf_map.get(iid, [])
        cls = classify_paper(title, abstract)

        row = {
            "source_id": f"SRC_{idx:04d}",
            "zotero_key": key,
            "doi": doi_clean,
            "first_author": (first_author or "Unknown").strip(),
            "year": year,
            "journal": (journal or "").strip(),
            "title": title,
            "item_type": tname,
            "has_local_pdf": len(pdfs) > 0,
            "pdf_path": pdfs[0] if pdfs else "",
            **cls,
        }
        row["priority_tier"] = assign_priority_tier(row)
        catalog_rows.append(row)

    # Sort queue by tier, family, year desc
    queue_rows = sorted(
        catalog_rows,
        key=lambda r: (r["priority_tier"], r["alloy_family_hint"], -r["year"], r["source_id"]),
    )

    raw_dir = PROJECT_ROOT / "data" / "raw"
    curated_dir = PROJECT_ROOT / "data" / "curated"
    raw_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(catalog_rows)
    df.to_csv(raw_dir / "zotero_catalog.csv", index=False)

    with open(raw_dir / "extraction_queue.json", "w", encoding="utf-8") as f:
        json.dump(queue_rows, f, indent=2, ensure_ascii=False)

    # Build gap audit report
    tier_counts = Counter(r["priority_tier"] for r in catalog_rows)
    fam_counts = Counter(r["alloy_family_hint"] for r in catalog_rows if r["paper_type"] in ("experimental", "mixed"))
    type_counts = Counter(r["paper_type"] for r in catalog_rows)
    pdf_count = sum(1 for r in catalog_rows if r["has_local_pdf"])
    ece_count = sum(1 for r in catalog_rows if r["has_elastocaloric_hint"])

    audit_lines = [
        "# Zotero Core Library Inventory & Direction-A Gap Audit",
        "",
        f"- **Total bibliographic items**: {len(catalog_rows)}",
        f"- **Items with local PDF on disk**: {pdf_count} / {len(catalog_rows)}",
        f"- **Items with DOI**: {sum(1 for r in catalog_rows if r['doi'])} / {len(catalog_rows)}",
        f"- **Elastocaloric/caloric mentions**: {ece_count}",
        "",
        "## 1. Paper Type Breakdown",
        "",
        "| Paper Type | Count |",
        "| :--- | ---: |",
    ]
    for k, v in type_counts.most_common():
        audit_lines.append(f"| `{k}` | {v} |")

    audit_lines += [
        "",
        "## 2. Extraction Priority Tiers",
        "",
        "| Tier | Meaning | Count |",
        "| :---: | :--- | ---: |",
        f"| **1** | Experimental/mixed point-defect & phase-diagram metallic STG (PDF ready) | {tier_counts[1]} |",
        f"| **2** | Experimental/mixed eCE, cold-rolled, nanoprecipitate, or beta-Ti STG (PDF ready) | {tier_counts[2]} |",
        f"| **3** | Reviews (cross-check / supplement mining) or experimental papers missing local PDF | {tier_counts[3]} |",
        f"| **4** | Pure simulation/theory or non-metallic oxide/ferroelectric | {tier_counts[4]} |",
        "",
        "## 3. Experimental/Mixed Alloy Family Distribution (LOFO Balance Check)",
        "",
        "| Alloy Family | Exp/Mixed Papers | LOFO Readiness |",
        "| :--- | ---: | :--- |",
    ]
    target_families = [
        "Beta-Ti",
        "Ti-Ni-X",
        "Ti-Pd-X",
        "Heusler-NiMnX",
        "Heusler-NiFeGa",
        "Heusler-CoNiGa",
        "Fe-Pd",
        "Cu-Al-X",
        "Cu-Zn-X",
        "Au-Cu-Al",
        "Other-Metallic",
        "Oxide/Non-Metallic",
    ]
    for fam in target_families:
        cnt = fam_counts.get(fam, 0)
        if fam == "Oxide/Non-Metallic":
            status = "Out of metallic scope (excluded)"
        elif cnt >= 15:
            status = "Strong core family"
        elif cnt >= 5:
            status = "Moderate — add 3–6 key phase-diagram papers if needed"
        else:
            status = "**GAP — targeted supplement recommended for LOFO**"
        audit_lines.append(f"| `{fam}` | {cnt} | {status} |")

    audit_lines += [
        "",
        "## 4. Recommended Targeted Supplements (~20–30 Papers for Direction A)",
        "",
        "To make Leave-One-Family-Out (LOFO) validation defensible at *Acta Mater. / npj Comput. Mater.* level, supplement the Zotero core with:",
        "1. **Cu-based STG (8–10 papers)**: `Cu-Al-Ni`, `Cu-Zn-Al`, `Cu-Al-Mn` strain glass & glassy tweed phase diagrams (e.g., Ren/Wang/Otsuka/Manosa groups).",
        "2. **Fe-Pd & Fe-based STG (5–8 papers)**: `Fe100-xPdx` composition phase diagram (`x_c ~ 31-32 at.% Pd`), `Fe-Ni-Co-Ti`, `Fe-Ga` strain glass papers.",
        "3. **Heusler STG (6–10 papers)**: `Ni-Co-Mn-In`, `Ni-Mn-Sn`, `Ni-Fe-Ga`, `Co-Ni-Ga` systematic doping series reporting both parent $M_s$ and $x_c$/$T_0$.",
        "4. **Missing local PDFs in Tier 3**: Check the 21 Zotero items lacking local PDFs and pull key experimental ones if they report unique alloy systems.",
        "",
    ]
    (raw_dir / "gap_audit.md").write_text("\n".join(audit_lines), encoding="utf-8")

    # Initialize curated CSV templates without clobbering existing curated edits
    if init_curated:
        sources_csv = curated_dir / "sources.csv"
        if not sources_csv.exists():
            src_rows = []
            for r in catalog_rows:
                status = "excluded_non_exp" if r["priority_tier"] == 4 else "pending"
                src_rows.append(
                    {
                        "source_id": r["source_id"],
                        "zotero_key": r["zotero_key"],
                        "doi": r["doi"],
                        "first_author": r["first_author"],
                        "year": r["year"],
                        "journal": r["journal"],
                        "title": r["title"],
                        "paper_type": r["paper_type"],
                        "alloy_family_hint": r["alloy_family_hint"],
                        "source_origin": "zotero_core",
                        "has_local_pdf": str(r["has_local_pdf"]).lower(),
                        "extraction_status": status,
                        "notes": f"auto_tier={r['priority_tier']}; mech_hint={r['defect_mechanism_hint']}",
                    }
                )
            pd.DataFrame(src_rows, columns=SOURCE_COLUMNS).to_csv(sources_csv, index=False)

        for fname, cols in (
            ("samples.csv", SAMPLE_COLUMNS),
            ("systems_xc.csv", SYSTEM_XC_COLUMNS),
            ("elastocaloric.csv", ELASTOCALORIC_COLUMNS),
        ):
            fpath = curated_dir / fname
            if not fpath.exists():
                with open(fpath, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(cols)

    return {
        "total": len(catalog_rows),
        "with_pdf": pdf_count,
        "tiers": dict(tier_counts),
        "exp_families": dict(fam_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local Zotero library for StrainGlassDB.")
    parser.add_argument("--zotero-dir", type=Path, default=Path.home() / "Zotero")
    parser.add_argument("--no-init-curated", action="store_true")
    args = parser.parse_args()

    summary = ingest_zotero(args.zotero_dir, init_curated=not args.no_init_curated)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
