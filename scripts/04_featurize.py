#!/usr/bin/env python3
"""Generate physics-descriptor feature matrices from validated StrainGlassDB CSV tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from strainglassdb.featurize import featurize_samples_df, featurize_systems_xc_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute physics descriptors for curated StrainGlassDB tables.")
    parser.add_argument("--curated-dir", type=Path, default=PROJECT_ROOT / "data" / "curated")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}

    samples_path = args.curated_dir / "samples.csv"
    if samples_path.exists():
        df_s = pd.read_csv(samples_path)
        out_s = featurize_samples_df(df_s)
        out_s.to_csv(args.out_dir / "samples_features.csv", index=False)
        summary["samples_rows"] = len(out_s)

    xc_path = args.curated_dir / "systems_xc.csv"
    if xc_path.exists():
        df_x = pd.read_csv(xc_path)
        out_x = featurize_systems_xc_df(df_x)
        out_x.to_csv(args.out_dir / "systems_xc_features.csv", index=False)
        summary["systems_xc_rows"] = len(out_x)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
