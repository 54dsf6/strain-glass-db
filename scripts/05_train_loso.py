#!/usr/bin/env python3
"""Train and evaluate leak-free Leave-One-System-Out (LOSO) models, SHAP attribution, and symbolic laws."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strainglassdb.featurize import featurize_samples_df, featurize_systems_xc_df
from strainglassdb.loso import (
    discover_symbolic_scaling_laws,
    run_loso_classification,
    run_loso_regression,
)
from strainglassdb.schema import formula_to_atomic_fractions

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PHYSICS_FEATURES = [
    "ea_mean",
    "ea_std",
    "r_mean_pm",
    "delta_r",
    "chi_mean",
    "delta_chi",
    "G_mean_GPa",
    "delta_G",
    "Tm_mean_K",
    "S_mix_R",
    "H_mix_kJ_mol",
    "Omega_param",
]

XC_PHYSICS_FEATURES = [
    "parent_Ms_K",
    "host_ea_mean",
    "host_r_mean_pm",
    "host_G_mean_GPa",
    "host_delta_r",
    "host_Ms_over_Tm",
    "dopant_r_rel_mismatch",
    "dopant_ea_abs_diff",
    "dopant_chi_abs_diff",
    "dopant_G_rel_mismatch",
    "dopant_Hmix_with_host",
    "defect_potency_proxy",
    "eshelby_r_GPa",
    "eshelby_potency_GPa",
]

XC_SYMBOLIC_FEATURES = [
    "parent_Ms_K",
    "host_Ms_over_Tm",
    "host_Ms_over_G",
    "dopant_r_rel_mismatch",
    "defect_potency_proxy",
    "eshelby_r_GPa",
    "eshelby_potency_GPa",
]


def _canon_comp(formula: str) -> str:
    fr = formula_to_atomic_fractions(str(formula))
    return "|".join(f"{k}:{round(v * 100.0, 1)}" for k, v in sorted(fr.items()))


def _make_synthetic_smoke_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic physics-consistent smoke-test data (strictly for pipeline CI, never scientific claims)."""
    rng = np.random.default_rng(42)
    xc_rows = [
        ("Ti-Ni-X", "Ti-Ni-Fe", "Ti50Ni50", "Fe", "Ni", 330.0),
        ("Ti-Ni-X", "Ti-Ni-Co", "Ti50Ni50", "Co", "Ni", 330.0),
        ("Ti-Ni-X", "Ti-Ni-Cr", "Ti50Ni50", "Cr", "Ni", 330.0),
        ("Ti-Pd-X", "Ti-Pd-Cr", "Ti50Pd50", "Cr", "Pd", 810.0),
        ("Ti-Pd-X", "Ti-Pd-Fe", "Ti50Pd50", "Fe", "Pd", 810.0),
        ("Fe-Pd", "Fe-Pd", "Fe70Pd30", "Pd", "Fe", 270.0),
        ("Heusler-NiMnX", "Ni-Mn-In", "Ni50Mn35In15", "Co", "Ni", 300.0),
        ("Cu-Al-X", "Cu-Al-Ni", "Cu70Al26Ni4", "Mn", "Cu", 380.0),
    ]
    df_xc_raw = pd.DataFrame(
        xc_rows,
        columns=["alloy_family", "alloy_system", "host_formula", "dopant_species", "replaced_species", "parent_Ms_K"],
    )
    df_xc = featurize_systems_xc_df(df_xc_raw)
    # Synthetic ground-truth scaling law for verification: xc ~ 0.0022 * parent_Ms_K / (defect_potency_proxy + 0.02)
    df_xc["xc_at_pct"] = (
        0.0022 * df_xc["parent_Ms_K"] / (df_xc["defect_potency_proxy"] + 0.02)
        + rng.normal(0, 0.25, size=len(df_xc))
    ).clip(0.5, 40.0)

    sample_specs = [
        ("Ti-Ni-X", "Ti-Ni-Fe", [("Ti50Ni48Fe2", "MT", 240.0), ("Ti50Ni45Fe5", "Crossover", 190.0), ("Ti50Ni42Fe8", "STG", 150.0)]),
        ("Ti-Ni-X", "Ti-Ni-Co", [("Ti50Ni46Co4", "MT", 230.0), ("Ti50Ni42Co8", "Crossover", 180.0), ("Ti50Ni38Co12", "STG", 140.0)]),
        ("Ti-Pd-X", "Ti-Pd-Cr", [("Ti50Pd46Cr4", "MT", 520.0), ("Ti50Pd42Cr8", "Crossover", 390.0), ("Ti50Pd38Cr12", "STG", 280.0)]),
        ("Beta-Ti", "Ti-Nb-O", [("Ti76Nb24", "MT", 260.0), ("Ti74Nb25O1", "Crossover", 210.0), ("Ti73Nb25O2", "STG", 170.0)]),
        ("Fe-Pd", "Fe-Pd", [("Fe71Pd29", "MT", 260.0), ("Fe68.5Pd31.5", "Crossover", 200.0), ("Fe67Pd33", "STG", 155.0)]),
        ("Cu-Al-X", "Cu-Al-Ni", [("Cu72Al24Ni4", "MT", 320.0), ("Cu70Al26Ni4", "Crossover", 240.0), ("Cu68Al28Ni4", "STG", 185.0)]),
    ]
    s_rows = []
    for fam, sys_name, comps in sample_specs:
        for formula, state, tval in comps:
            s_rows.append(
                {
                    "alloy_family": fam,
                    "alloy_system": sys_name,
                    "formula_raw": formula,
                    "defect_mechanism": "point_defect",
                    "phase_state": state,
                    "T0_K": tval if state in ("STG", "Crossover") else np.nan,
                    "T_char_K": tval,
                }
            )
    df_s = featurize_samples_df(pd.DataFrame(s_rows))
    return df_s, df_xc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free LOSO CV + SHAP + symbolic scaling-law search.")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--group-col", type=str, default="alloy_system", choices=["alloy_system", "alloy_family"])
    parser.add_argument("--track", type=str, default="point_defect", choices=["point_defect", "all"])
    parser.add_argument("--demo-synthetic", action="store_true", help="Run smoke test on synthetic data only.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "mode": "synthetic_smoke" if args.demo_synthetic else "curated",
        "group_col": args.group_col,
        "track": args.track,
    }

    if args.demo_synthetic:
        df_samples, df_xc = _make_synthetic_smoke_data()
    else:
        s_path = args.processed_dir / "samples_features.csv"
        x_path = args.processed_dir / "systems_xc_features.csv"
        df_samples = pd.read_csv(s_path) if s_path.exists() else pd.DataFrame()
        df_xc = pd.read_csv(x_path) if x_path.exists() else pd.DataFrame()

    if not df_samples.empty:
        if args.track == "point_defect" and "defect_mechanism" in df_samples.columns:
            df_samples = df_samples[df_samples["defect_mechanism"] == "point_defect"].copy()
        df_samples["canon_comp"] = df_samples["formula_raw"].map(_canon_comp)
        comp_guard = "canon_comp" if args.group_col == "alloy_system" else None

        # 1a. Full phase-state LOSO classification
        if df_samples[args.group_col].nunique() >= 3 and df_samples["phase_state"].nunique() >= 2:
            cls_res = run_loso_classification(
                df_samples,
                SAMPLE_PHYSICS_FEATURES,
                target_col="phase_state",
                group_col=args.group_col,
                comp_col=comp_guard,
            )
            report["phase_classification"] = [
                {
                    "model": r.model_name,
                    "n_samples": r.n_samples,
                    "n_groups": r.n_groups,
                    "macro_f1": round(r.macro_f1, 4),
                    "balanced_accuracy": round(r.balanced_accuracy, 4),
                }
                for r in cls_res
            ]

        # 1b. Binary MT vs STG LOSO classification
        df_bin = df_samples[df_samples["phase_state"].isin(["MT", "STG"])].copy()
        if len(df_bin) >= 6 and df_bin[args.group_col].nunique() >= 3 and df_bin["phase_state"].nunique() == 2:
            bin_res = run_loso_classification(
                df_bin,
                SAMPLE_PHYSICS_FEATURES,
                target_col="phase_state",
                group_col=args.group_col,
                comp_col=comp_guard,
            )
            report["binary_MT_vs_STG"] = [
                {
                    "model": r.model_name,
                    "n_samples": r.n_samples,
                    "n_groups": r.n_groups,
                    "macro_f1": round(r.macro_f1, 4),
                    "balanced_accuracy": round(r.balanced_accuracy, 4),
                    "roc_auc": round(r.roc_auc, 4) if r.roc_auc is not None else None,
                }
                for r in bin_res
            ]

        # 2. T0 regression
        df_t0 = df_samples.dropna(subset=["T0_K"])
        if len(df_t0) >= 6 and df_t0[args.group_col].nunique() >= 3:
            reg_res = run_loso_regression(
                df_t0,
                SAMPLE_PHYSICS_FEATURES,
                target_col="T0_K",
                group_col=args.group_col,
                comp_col=comp_guard,
            )
            report["T0_regression"] = [
                {
                    "model": r.model_name,
                    "n_samples": r.n_samples,
                    "n_groups": r.n_groups,
                    "loso_mae_K": round(r.mae, 2),
                    "loso_rmse_K": round(r.rmse, 2),
                    "loso_r2": round(r.r2, 4),
                    "spearman_r": round(r.spearman_r, 4),
                    "top_shap": dict(list(r.shap_mean_abs.items())[:5]),
                }
                for r in reg_res
            ]

    # 3. Series-level x_c LOSO regression + symbolic scaling law discovery
    if not df_xc.empty:
        if args.track == "point_defect" and "defect_mechanism" in df_xc.columns:
            df_xc = df_xc[df_xc["defect_mechanism"] == "point_defect"].copy()
    if not df_xc.empty and len(df_xc) >= 5 and df_xc[args.group_col].nunique() >= 3:
        xc_feats = [c for c in XC_PHYSICS_FEATURES if c in df_xc.columns]
        sym_feats = [c for c in XC_SYMBOLIC_FEATURES if c in df_xc.columns]
        xc_reg = run_loso_regression(
            df_xc, xc_feats, target_col="xc_at_pct", group_col=args.group_col
        )
        sym_df = discover_symbolic_scaling_laws(
            df_xc,
            feature_cols=sym_feats,
            target_col="xc_at_pct",
            group_col=args.group_col,
            top_k=8,
        )
        report["xc_regression"] = [
            {
                "model": r.model_name,
                "n_series": r.n_samples,
                "n_groups": r.n_groups,
                "loso_mae_atpct": round(r.mae, 3),
                "loso_rmse_atpct": round(r.rmse, 3),
                "loso_r2": round(r.r2, 4),
                "spearman_r": round(r.spearman_r, 4),
                "top_shap": dict(list(r.shap_mean_abs.items())[:5]),
            }
            for r in xc_reg
        ]
        report["xc_symbolic_laws_top8"] = sym_df.to_dict(orient="records")
        if not args.demo_synthetic:
            sym_df.to_csv(args.out_dir / f"xc_symbolic_laws_{args.group_col}_{args.track}.csv", index=False)
            sym_df.to_csv(args.out_dir / "xc_symbolic_laws.csv", index=False)

    if args.demo_synthetic:
        out_name = "smoke_test_report.json"
        (args.out_dir / out_name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        (args.out_dir / f"loso_report_{args.group_col}_{args.track}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (args.out_dir / f"loso_report_{args.group_col}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
