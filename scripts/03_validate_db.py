#!/usr/bin/env python3
"""Strict schema, physical-consistency, and referential-integrity auditor for StrainGlassDB."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from strainglassdb.schema import (
    ELASTOCALORIC_COLUMNS,
    SAMPLE_COLUMNS,
    SOURCE_COLUMNS,
    SYSTEM_XC_COLUMNS,
    ElastocaloricRecord,
    SampleRecord,
    SourceRecord,
    SystemXcRecord,
    normalize_doi,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _clean_row(row: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in row.items():
        if pd.isna(v):
            cleaned[k] = None
        elif isinstance(v, str) and v.strip() == "":
            cleaned[k] = None
        else:
            cleaned[k] = v
    return cleaned


def validate_database(curated_dir: Path) -> tuple[bool, dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}

    table_specs = [
        ("sources.csv", SOURCE_COLUMNS, SourceRecord, "source_id"),
        ("samples.csv", SAMPLE_COLUMNS, SampleRecord, "sample_id"),
        ("systems_xc.csv", SYSTEM_XC_COLUMNS, SystemXcRecord, "series_id"),
        ("elastocaloric.csv", ELASTOCALORIC_COLUMNS, ElastocaloricRecord, "ece_id"),
    ]

    dfs: dict[str, pd.DataFrame] = {}

    for fname, expected_cols, model_cls, pk in table_specs:
        fpath = curated_dir / fname
        if not fpath.exists():
            errors.append(f"Missing required table: {fpath}")
            continue
        df = pd.read_csv(fpath, dtype=str)
        dfs[fname] = df
        counts[fname] = len(df)

        missing_cols = [c for c in expected_cols if c not in df.columns]
        if missing_cols:
            errors.append(f"{fname}: missing columns {missing_cols}")
            continue

        # Primary key uniqueness
        if len(df) > 0:
            dups = df[pk][df[pk].duplicated()].tolist()
            if dups:
                errors.append(f"{fname}: duplicate primary keys {dups[:10]}")

        for idx, raw_row in df.iterrows():
            cleaned = _clean_row(raw_row.to_dict())
            try:
                model_cls.model_validate(cleaned)
            except ValidationError as exc:
                first_err = exc.errors()[0]
                errors.append(
                    f"{fname} row {idx + 2} ({cleaned.get(pk, '?')}): {first_err['loc']} -> {first_err['msg']}"
                )

    # Cross-table referential integrity
    if "sources.csv" in dfs and len(dfs["sources.csv"]) > 0:
        src_df = dfs["sources.csv"]
        src_doi_map = {
            str(r["source_id"]): normalize_doi(str(r["doi"]))
            for _, r in src_df.iterrows()
            if pd.notna(r["source_id"]) and pd.notna(r["doi"])
        }

        for child_name, pk in (("samples.csv", "sample_id"), ("systems_xc.csv", "series_id"), ("elastocaloric.csv", "ece_id")):
            if child_name not in dfs or dfs[child_name].empty:
                continue
            cdf = dfs[child_name]
            for idx, r in cdf.iterrows():
                sid = str(r["source_id"])
                doi = normalize_doi(str(r["doi"])) if pd.notna(r["doi"]) else ""
                if sid not in src_doi_map:
                    errors.append(f"{child_name} row {idx + 2} ({r[pk]}): unknown source_id '{sid}'")
                elif src_doi_map[sid] != doi:
                    errors.append(
                        f"{child_name} row {idx + 2} ({r[pk]}): doi '{doi}' != sources.csv doi '{src_doi_map[sid]}'"
                    )

    if "samples.csv" in dfs and "elastocaloric.csv" in dfs and not dfs["elastocaloric.csv"].empty:
        valid_sample_ids = set(dfs["samples.csv"]["sample_id"].dropna().astype(str))
        for idx, r in dfs["elastocaloric.csv"].iterrows():
            if str(r["sample_id"]) not in valid_sample_ids:
                errors.append(
                    f"elastocaloric.csv row {idx + 2} ({r['ece_id']}): unknown sample_id '{r['sample_id']}'"
                )

    # Bidirectional foreign-key checks between samples.csv and systems_xc.csv
    if "samples.csv" in dfs and "systems_xc.csv" in dfs and not dfs["systems_xc.csv"].empty:
        valid_series_ids = set(dfs["systems_xc.csv"]["series_id"].dropna().astype(str))
        valid_sample_ids = set(dfs["samples.csv"]["sample_id"].dropna().astype(str))
        if "series_id" in dfs["samples.csv"].columns:
            for idx, r in dfs["samples.csv"].iterrows():
                sv = r.get("series_id")
                if pd.notna(sv) and str(sv).strip() and str(sv).strip() not in valid_series_ids:
                    errors.append(
                        f"samples.csv row {idx + 2} ({r['sample_id']}): unknown series_id '{sv}'"
                    )
        sample_lookup = dfs["samples.csv"].set_index("sample_id")
        for fk_col in ("mt_sample_id", "stg_sample_id"):
            if fk_col in dfs["systems_xc.csv"].columns:
                for idx, r in dfs["systems_xc.csv"].iterrows():
                    sv = r.get(fk_col)
                    if pd.notna(sv) and str(sv).strip() and str(sv).strip() not in valid_sample_ids:
                        errors.append(
                            f"systems_xc.csv row {idx + 2} ({r['series_id']}): unknown {fk_col} '{sv}'"
                        )
        # Semantic endpoint, same-series FK & bracket-coverage checks on systems_xc.csv
        def _parse_req_float(val: Any) -> float | None:
            if pd.isna(val):
                return None
            if isinstance(val, str) and not val.strip():
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            return f if math.isfinite(f) else None

        for idx, r in dfs["systems_xc.csv"].iterrows():
            sid = str(r["series_id"])
            btype = str(r.get("boundary_type", ""))
            host_src = str(r.get("host_ms_source", "")).strip()
            mt_id = str(r.get("mt_sample_id", "")).strip() if pd.notna(r.get("mt_sample_id")) else ""
            stg_id = str(r.get("stg_sample_id", "")).strip() if pd.notna(r.get("stg_sample_id")) else ""

            # Required discrete bracket bounds & conservative covering radius (whitespace-safe numeric parsing)
            lo_v = _parse_req_float(r.get("x_mt_max_at_pct"))
            hi_v = _parse_req_float(r.get("x_stg_min_at_pct"))
            xc_v = _parse_req_float(r.get("xc_at_pct"))
            unc_v = _parse_req_float(r.get("xc_uncertainty_at_pct"))
            if lo_v is None or hi_v is None:
                errors.append(
                    f"systems_xc.csv row {idx + 2} ({sid}): x_mt_max_at_pct and x_stg_min_at_pct must be valid finite numbers"
                )
            elif xc_v is not None:
                if xc_v < lo_v - 1e-6 or xc_v > hi_v + 1e-6:
                    errors.append(
                        f"systems_xc.csv row {idx + 2} ({sid}): xc_at_pct={xc_v:.3f} outside closed bracket [{lo_v:.3f}, {hi_v:.3f}]"
                    )
                if unc_v is None:
                    errors.append(
                        f"systems_xc.csv row {idx + 2} ({sid}): xc_uncertainty_at_pct is required to cover discrete bracket"
                    )
                elif (xc_v - unc_v) > lo_v + 1e-6 or (xc_v + unc_v) < hi_v - 1e-6:
                    errors.append(
                        f"systems_xc.csv row {idx + 2} ({sid}): [xc-unc, xc+unc]=[{xc_v-unc_v:.3f}, {xc_v+unc_v:.3f}] does not cover discrete bracket [{lo_v:.3f}, {hi_v:.3f}]"
                    )

            # Upper endpoint is always required and must belong to this exact series_id
            if not stg_id:
                errors.append(f"systems_xc.csv row {idx + 2} ({sid}): stg_sample_id is required and cannot be empty")
            elif stg_id in sample_lookup.index:
                stg_row = sample_lookup.loc[stg_id]
                stg_sid = str(stg_row.get("series_id", "")).strip() if pd.notna(stg_row.get("series_id")) else ""
                if stg_sid != sid:
                    errors.append(
                        f"systems_xc.csv row {idx + 2} ({sid}): stg_sample_id '{stg_id}' belongs to series_id '{stg_sid}', expected '{sid}'"
                    )
                if btype == "mt_vanishing_to_vf_stg":
                    stg_ph = str(stg_row["phase_state"])
                    stg_tier = str(stg_row["stg_evidence_tier"])
                    if stg_ph != "STG" or stg_tier != "vf_confirmed":
                        errors.append(
                            f"systems_xc.csv row {idx + 2} ({sid}): boundary_type='mt_vanishing_to_vf_stg' requires STG+vf_confirmed upper endpoint, got ({stg_ph}, {stg_tier}) on '{stg_id}'"
                        )

            # Lower endpoint: empty ONLY when literature_anchor host at x_mt_max == 0; otherwise required & same series_id
            if not mt_id:
                lo_ok = lo_v is not None and abs(lo_v) < 1e-9
                if not (host_src == "literature_anchor" and lo_ok):
                    errors.append(
                        f"systems_xc.csv row {idx + 2} ({sid}): mt_sample_id may only be empty when host_ms_source=='literature_anchor' and x_mt_max_at_pct==0"
                    )
            elif mt_id in sample_lookup.index:
                mt_row = sample_lookup.loc[mt_id]
                mt_sid = str(mt_row.get("series_id", "")).strip() if pd.notna(mt_row.get("series_id")) else ""
                if mt_sid != sid:
                    errors.append(
                        f"systems_xc.csv row {idx + 2} ({sid}): mt_sample_id '{mt_id}' belongs to series_id '{mt_sid}', expected '{sid}'"
                    )
                mt_ph = str(mt_row["phase_state"])
                if mt_ph not in {"MT", "Crossover"}:
                    errors.append(
                        f"systems_xc.csv row {idx + 2} ({sid}): mt_sample_id '{mt_id}' has unexpected phase_state '{mt_ph}'"
                    )

    # Conflict check on samples.csv grouped by (formula, processing, anneal T/t, cold_work, Ms_branch)
    if "samples.csv" in dfs and len(dfs["samples.csv"]) > 1:
        sdf = dfs["samples.csv"].copy()
        for col in ("T0_K", "Ms_K"):
            sdf[col] = pd.to_numeric(sdf[col], errors="coerce")
        grp_cols = ["formula_raw", "processing_state", "anneal_temp_K", "anneal_time_h", "cold_work_pct", "Ms_branch"]
        grp_cols = [c for c in grp_cols if c in sdf.columns]
        grouped = sdf.groupby(grp_cols, dropna=False)
        for key_vals, g in grouped:
            formula = key_vals[0]
            proc = key_vals[1]
            branch = key_vals[-1] if "Ms_branch" in grp_cols else None
            for col in ("T0_K", "Ms_K"):
                vals = g[col].dropna()
                if len(vals) >= 2 and (vals.max() - vals.min()) > 25.0:
                    warnings.append(
                        f"Conflict candidate ({formula}, {proc}, branch={branch}): {col} spans {vals.min():.1f}–{vals.max():.1f} K across {list(g['source_id'])}"
                    )

    report = {
        "valid": len(errors) == 0,
        "row_counts": counts,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors[:50],
        "warnings": warnings[:50],
    }
    return len(errors) == 0, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate curated StrainGlassDB CSV tables.")
    parser.add_argument("--curated-dir", type=Path, default=PROJECT_ROOT / "data" / "curated")
    args = parser.parse_args()

    ok, report = validate_database(args.curated_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
