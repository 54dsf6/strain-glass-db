#!/usr/bin/env python3
"""Comprehensive benchmark, 6-tier extrapolation ladder, nested LOFO,
equal-input rescue controls, leverage sensitivity, and publication figures (Figs 1-5).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from strainglassdb.loso import (
    fit_eval_ratio_law_oof,
    run_loso_regression,
    run_nested_lofo_named_ratios,
    run_nested_lofo_symbolic_search,
)
from strainglassdb.schema import formula_to_atomic_fractions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = PROJECT_ROOT / "data" / "processed"
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
RES_DIR = PROJECT_ROOT / "results"
FIG_DIR = RES_DIR / "figures"

SAMPLE_FEATS = [
    "ea_mean",
    "ea_std",
    "r_mean_pm",
    "delta_r",
    "chi_mean",
    "delta_chi",
    "G_mean_GPa",
    "B_mean_GPa",
    "delta_G",
    "Tm_mean_K",
    "mass_mean_u",
    "S_mix_R",
    "H_mix_kJ_mol",
    "Omega_param",
]

XC_ML_FEATS = [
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

XC_SYMBOLIC_FEATS = [
    "parent_Ms_K",
    "host_Ms_over_Tm",
    "host_Ms_over_G",
    "dopant_r_rel_mismatch",
    "defect_potency_proxy",
    "eshelby_r_GPa",
    "eshelby_potency_GPa",
]

FAMILY_COLORS = {
    "Ti-Ni-X": "#0072B2",
    "Ti-Pd-X": "#D55E00",
    "Heusler-NiMnX": "#009E73",
    "Heusler-NiFeGa": "#CC79A7",
    "Fe-Pd": "#E69F00",
    "Other-Metallic": "#56B4E9",
    "Beta-Ti": "#6A3D9A",
    "Au-Cu-Al": "#8C564B",
    "Cu-Al-X": "#999999",
}

FAMILY_MARKERS = {
    "Ti-Ni-X": "o",
    "Ti-Pd-X": "s",
    "Heusler-NiMnX": "^",
    "Heusler-NiFeGa": "D",
    "Fe-Pd": "v",
    "Other-Metallic": "P",
    "Beta-Ti": "X",
    "Au-Cu-Al": "*",
    "Cu-Al-X": "h",
}


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _canon_comp(formula: str) -> str:
    fr = formula_to_atomic_fractions(str(formula))
    return "|".join(f"{k}:{round(v * 100.0, 1)}" for k, v in sorted(fr.items()))


def run_six_tier_extrapolation_ladder(df_s: pd.DataFrame) -> pd.DataFrame:
    """Evaluate 6 progressively stricter split tiers separating duplicate leakage from extrapolation difficulty."""
    rows: list[dict[str, Any]] = []
    clf_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=2, class_weight="balanced", random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42
        ),
    }
    reg_models = {
        "TrainMean": None,
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42
        ),
    }

    for track_name, sub_track in [
        ("point_defect", df_s[df_s["defect_mechanism"] == "point_defect"]),
        ("all", df_s),
    ]:
        # 1. Binary MT vs STG
        sub_bin = sub_track[sub_track["phase_state"].isin(["MT", "STG"])].copy().reset_index(drop=True)
        sub_bin["base_grp"] = sub_bin["base_system"].fillna(sub_bin["alloy_system"]).astype(str)
        X_b = sub_bin[SAMPLE_FEATS].astype(float)
        y_b = (sub_bin["phase_state"] == "STG").astype(int).values
        bin_splits = [
            ("Random 5-Fold", list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_b, y_b)), False),
            ("Formula-Grouped", list(GroupKFold(5).split(X_b, y_b, sub_bin["canon_comp"])), False),
            ("Leave-One-Source", list(LeaveOneGroupOut().split(X_b, y_b, sub_bin["source_id"])), True),
            ("LOSO (System)", list(LeaveOneGroupOut().split(X_b, y_b, sub_bin["alloy_system"])), True),
            ("Leave-One-BaseSystem", list(LeaveOneGroupOut().split(X_b, y_b, sub_bin["base_grp"])), True),
            ("LOFO (Family)", list(LeaveOneGroupOut().split(X_b, y_b, sub_bin["alloy_family"])), True),
        ]
        for mname, est in clf_models.items():
            for sname, sp, guard in bin_splits:
                oof_p = np.zeros(len(sub_bin))
                oof_y = np.zeros(len(sub_bin), dtype=int)
                for tr, te in sp:
                    if guard:
                        te_c = set(sub_bin.iloc[te]["canon_comp"])
                        tr = np.array([i for i in tr if sub_bin.iloc[i]["canon_comp"] not in te_c], dtype=int)
                    pipe = Pipeline(
                        [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", clone(est))]
                    )
                    pipe.fit(X_b.iloc[tr], y_b[tr])
                    oof_p[te] = pipe.predict_proba(X_b.iloc[te])[:, 1]
                    oof_y[te] = (oof_p[te] >= 0.5).astype(int)
                rows.append(
                    {
                        "task": "MT_vs_STG",
                        "track": track_name,
                        "model": mname,
                        "cv_tier": sname,
                        "n_samples": len(sub_bin),
                        "primary_metric_name": "ROC_AUC",
                        "primary_metric": round(float(roc_auc_score(y_b, oof_p)), 4),
                        "secondary_metric_name": "Macro_F1",
                        "secondary_metric": round(float(f1_score(y_b, oof_y, average="macro")), 4),
                        "tertiary_metric_name": "BalAcc",
                        "tertiary_metric": round(float(balanced_accuracy_score(y_b, oof_y)), 4),
                    }
                )

        # 2. Temperature regressions: T0_K, Tg_K, Ms_K
        for target in ["T0_K", "Tg_K", "Ms_K"]:
            sub_r = sub_track.dropna(subset=[target]).copy().reset_index(drop=True)
            sub_r["base_grp"] = sub_r["base_system"].fillna(sub_r["alloy_system"]).astype(str)
            X_r = sub_r[SAMPLE_FEATS].astype(float)
            y_r = sub_r[target].astype(float).values
            reg_splits = [
                ("Random 5-Fold", list(KFold(5, shuffle=True, random_state=42).split(X_r, y_r)), False),
                ("Formula-Grouped", list(GroupKFold(5).split(X_r, y_r, sub_r["canon_comp"])), False),
                ("Leave-One-Source", list(LeaveOneGroupOut().split(X_r, y_r, sub_r["source_id"])), True),
                ("LOSO (System)", list(LeaveOneGroupOut().split(X_r, y_r, sub_r["alloy_system"])), True),
                ("Leave-One-BaseSystem", list(LeaveOneGroupOut().split(X_r, y_r, sub_r["base_grp"])), True),
                ("LOFO (Family)", list(LeaveOneGroupOut().split(X_r, y_r, sub_r["alloy_family"])), True),
            ]
            for mname, est in reg_models.items():
                for sname, sp, guard in reg_splits:
                    oof = np.zeros(len(sub_r))
                    for tr, te in sp:
                        if guard:
                            te_c = set(sub_r.iloc[te]["canon_comp"])
                            tr = np.array([i for i in tr if sub_r.iloc[i]["canon_comp"] not in te_c], dtype=int)
                        if est is None:
                            oof[te] = float(np.mean(y_r[tr]))
                        else:
                            pipe = Pipeline(
                                [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", clone(est))]
                            )
                            pipe.fit(X_r.iloc[tr], y_r[tr])
                            oof[te] = pipe.predict(X_r.iloc[te])
                    rho = float(spearmanr(y_r, oof).statistic) if np.std(oof) > 1e-12 else float("nan")
                    rows.append(
                        {
                            "task": target,
                            "track": track_name,
                            "model": mname,
                            "cv_tier": sname,
                            "n_samples": len(sub_r),
                            "primary_metric_name": "R2",
                            "primary_metric": round(float(r2_score(y_r, oof)), 4),
                            "secondary_metric_name": "MAE_K",
                            "secondary_metric": round(float(mean_absolute_error(y_r, oof)), 2),
                            "tertiary_metric_name": "Spearman_r",
                            "tertiary_metric": round(rho, 4) if np.isfinite(rho) else None,
                        }
                    )

    return pd.DataFrame(rows)


def run_xc_scaling_sensitivity_and_rescue(df_s: pd.DataFrame, df_x: pd.DataFrame) -> dict[str, Any]:
    """Run fixed Eshelby laws, nested LOFO, leverage sensitivity, Tier-B diagnostics, and equal-input LOFO rescue."""
    out: dict[str, Any] = {}
    oof_records: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    rescue_rows: list[dict[str, Any]] = []

    # Strict core_vf_clean requires stg_sample_id to have phase_state=='STG' AND stg_evidence_tier=='vf_confirmed'
    s_idx = df_s.set_index("sample_id")
    is_strict_vf = df_x.apply(
        lambda r: (
            r["defect_mechanism"] == "point_defect"
            and r["boundary_type"] == "mt_vanishing_to_vf_stg"
            and pd.notna(r["stg_sample_id"])
            and str(r["stg_sample_id"]) in s_idx.index
            and s_idx.at[str(r["stg_sample_id"]), "phase_state"] == "STG"
            and s_idx.at[str(r["stg_sample_id"]), "stg_evidence_tier"] == "vf_confirmed"
        ),
        axis=1,
    )

    subsets = [
        ("core_vf_clean", df_x[is_strict_vf].copy().reset_index(drop=True)),
        ("point_defect", df_x[df_x["defect_mechanism"] == "point_defect"].copy().reset_index(drop=True)),
        ("all", df_x.copy().reset_index(drop=True)),
    ]

    law_specs = [
        ("Eshelby_Homologous_Size", "host_Ms_over_Tm", "eshelby_r_GPa"),
        ("Eshelby_Homologous_Potency", "host_Ms_over_Tm", "eshelby_potency_GPa"),
        ("Eshelby_Ms_Potency", "parent_Ms_K", "eshelby_potency_GPa"),
        ("Potency_Only", "parent_Ms_K", "defect_potency_proxy"),
        ("Size_Only", "parent_Ms_K", "dopant_r_rel_mismatch"),
    ]

    for track_name, sub_x in subsets:
        track_res: dict[str, Any] = {
            "n_series": int(len(sub_x)),
            "n_families": int(sub_x["alloy_family"].nunique()),
        }

        # Black-box ML baselines
        for gcol in ["alloy_system", "alloy_family"]:
            ml_res = run_loso_regression(sub_x, XC_ML_FEATS, "xc_at_pct", gcol, compute_shap=False)
            track_res[f"ml_{gcol}"] = [
                {
                    "model": r.model_name,
                    "mae": round(r.mae, 3),
                    "rmse": round(r.rmse, 3),
                    "r2": round(r.r2, 4),
                    "spearman_r": round(r.spearman_r, 4),
                }
                for r in ml_res
            ]

        # Fixed Tier-A Ratio Laws (bounded 1D profile optimizer)
        laws_out: dict[str, Any] = {}
        ens_oof_lofo_list = []
        for lname, num_c, den_c in law_specs:
            laws_out[lname] = {}
            for gcol in ["alloy_system", "alloy_family"]:
                res = fit_eval_ratio_law_oof(sub_x, num_c, den_c, "xc_at_pct", gcol)
                laws_out[lname][gcol] = {
                    "expression": res["expression"],
                    "mae": round(res["mae"], 3),
                    "rmse": round(res["rmse"], 3),
                    "r2": round(res["r2"], 4),
                    "spearman_r": round(res["spearman_r"], 4),
                    "full_a": round(res["full_a"], 5),
                    "full_c": round(res["full_c"], 5),
                    "fold_a_mean_std": f"{res['fold_a_mean']:.4g} +/- {res['fold_a_std']:.3g}",
                    "fold_c_mean_std": f"{res['fold_c_mean']:.4g} +/- {res['fold_c_std']:.3g}",
                }
                if gcol == "alloy_family" and lname in (
                    "Eshelby_Homologous_Size",
                    "Eshelby_Homologous_Potency",
                    "Eshelby_Ms_Potency",
                ):
                    ens_oof_lofo_list.append(res["oof_df"]["y_pred_oof"].values)
                    for fp in res["fold_params"]:
                        fold_rows.append(
                            {
                                "track": track_name,
                                "law": lname,
                                "held_out_family": fp["held_out_group"],
                                "a": round(fp["a"], 5),
                                "c": round(fp["c"], 5),
                            }
                        )
                    odf = res["oof_df"][
                        [
                            "series_id",
                            "source_id",
                            "alloy_family",
                            "alloy_system",
                            "host_formula",
                            "dopant_species",
                            "defect_mechanism",
                            "boundary_type",
                            "host_ms_source",
                            "parent_Ms_K",
                            "host_Tm_mean_K",
                            "host_G_mean_GPa",
                            "eshelby_r_GPa",
                            "eshelby_potency_GPa",
                            "dMs_dx_K_per_atpct",
                            "thermo_Ms_over_dMs",
                            "xc_at_pct",
                            "xc_uncertainty_at_pct",
                            "y_pred_oof",
                            "abs_err",
                        ]
                    ].copy()
                    odf["track"] = track_name
                    odf["law"] = lname
                    oof_records.append(odf)
        track_res["tier_a_laws"] = laws_out

        # 3-law Ensemble OOF metrics & calibrated empirical Q90 residual
        y_true_x = sub_x["xc_at_pct"].astype(float).values
        ens_oof = np.mean(np.vstack(ens_oof_lofo_list), axis=0)
        ens_abs_err = np.abs(y_true_x - ens_oof)
        track_res["tier_a_3law_ensemble_lofo"] = {
            "mae": round(float(mean_absolute_error(y_true_x, ens_oof)), 3),
            "rmse": round(float(root_mean_squared_error(y_true_x, ens_oof)), 3),
            "r2": round(float(r2_score(y_true_x, ens_oof)), 4),
            "spearman_r": round(float(spearmanr(y_true_x, ens_oof).statistic), 4),
            "oof_q90_abs_err": round(float(np.quantile(ens_abs_err, 0.90)), 3),
        }

        # Nested LOFO: 98-candidate full search vs 20 ordered ratio pool vs 5 named physical ratios
        nested_98 = run_nested_lofo_symbolic_search(sub_x, XC_SYMBOLIC_FEATS, "xc_at_pct", "alloy_family")
        nested_20_ratio = run_nested_lofo_symbolic_search(
            sub_x,
            ["parent_Ms_K", "host_Ms_over_Tm", "eshelby_r_GPa", "eshelby_potency_GPa", "defect_potency_proxy"],
            "xc_at_pct",
            "alloy_family",
            allowed_families={"ratio_2d"},
        )
        nested_5_named = run_nested_lofo_named_ratios(sub_x, law_specs, "xc_at_pct", "alloy_family")
        track_res["nested_lofo"] = {
            "full_98_search": {
                "mae": round(nested_98["nested_mae"], 3),
                "rmse": round(nested_98["nested_rmse"], 3),
                "r2": round(nested_98["nested_r2"], 4),
                "selected_per_fold": nested_98["selected_per_fold"],
            },
            "ordered_20_ratio_pool": {
                "mae": round(nested_20_ratio["nested_mae"], 3),
                "rmse": round(nested_20_ratio["nested_rmse"], 3),
                "r2": round(nested_20_ratio["nested_r2"], 4),
            },
            "named_5_physical_ratios": {
                "mae": round(nested_5_named["nested_mae"], 3),
                "rmse": round(nested_5_named["nested_rmse"], 3),
                "r2": round(nested_5_named["nested_r2"], 4),
                "selected_per_fold": nested_5_named["selected_per_fold"],
            },
        }

        # High-Ms leverage sensitivity (on Eshelby_Homologous_Size & Eshelby_Homologous_Potency)
        for lname, num_c, den_c in [
            ("Eshelby_Homologous_Size", "host_Ms_over_Tm", "eshelby_r_GPa"),
            ("Eshelby_Homologous_Potency", "host_Ms_over_Tm", "eshelby_potency_GPa"),
        ]:
            for drop_label, mask in [
                ("full", np.ones(len(sub_x), dtype=bool)),
                ("drop_XC_029_862K", sub_x["series_id"].values != "XC_029"),
                ("drop_TiPd_810K", sub_x["alloy_family"].values != "Ti-Pd-X"),
                ("drop_all_highMs_gt800K", sub_x["parent_Ms_K"].astype(float).values < 800.0),
            ]:
                sub_lev = sub_x[mask].copy().reset_index(drop=True)
                if len(sub_lev) < 6 or sub_lev["alloy_family"].nunique() < 3:
                    continue
                lr = fit_eval_ratio_law_oof(sub_lev, num_c, den_c, "xc_at_pct", "alloy_family")
                sens_rows.append(
                    {
                        "track": track_name,
                        "law": lname,
                        "condition": drop_label,
                        "n_series": len(sub_lev),
                        "n_families": int(sub_lev["alloy_family"].nunique()),
                        "lofo_mae": round(lr["mae"], 3),
                        "lofo_rmse": round(lr["rmse"], 3),
                        "lofo_r2": round(lr["r2"], 4),
                    }
                )

        # Tier-B Thermodynamic Collapse Diagnostics (including individual q_i spread!)
        sub_th = sub_x.dropna(subset=["thermo_Ms_over_dMs"]).copy().reset_index(drop=True)
        x_th = sub_th["thermo_Ms_over_dMs"].astype(float).values
        y_th = sub_th["xc_at_pct"].astype(float).values
        q_i = y_th / x_th  # Individual suppression fraction: xc * |dMs/dx| / Ms_host
        th_out: dict[str, Any] = {
            "n_series": int(len(sub_th)),
            "q_i_median": round(float(np.median(q_i)), 3),
            "q_i_iqr": [round(float(np.quantile(q_i, 0.25)), 3), round(float(np.quantile(q_i, 0.75)), 3)],
            "q_i_min_max": [round(float(np.min(q_i)), 3), round(float(np.max(q_i)), 3)],
            "n_q_gt_1": int(np.sum(q_i > 1.0)),
        }
        for gcol in ["alloy_system", "alloy_family"]:
            groups = sub_th[gcol].astype(str).values
            oof_p = np.zeros_like(y_th)
            ks = []
            for tr, te in LeaveOneGroupOut().split(x_th, y_th, groups):
                k = float(np.dot(x_th[tr], y_th[tr]) / np.dot(x_th[tr], x_th[tr]))
                ks.append(k)
                oof_p[te] = k * x_th[te]
            k_full = float(np.dot(x_th, y_th) / np.dot(x_th, x_th))
            th_out[gcol] = {
                "k_full": round(k_full, 4),
                "k_fold_mean": round(float(np.mean(ks)), 4),
                "k_fold_std": round(float(np.std(ks)), 4),
                "mae": round(float(mean_absolute_error(y_th, oof_p)), 3),
                "rmse": round(float(root_mean_squared_error(y_th, oof_p)), 3),
                "r2": round(float(r2_score(y_th, oof_p)), 4),
                "pearson_r": round(float(pearsonr(y_th, oof_p).statistic), 4),
                "spearman_r": round(float(spearmanr(y_th, oof_p).statistic), 4),
            }
        track_res["tier_b_thermodynamic_diagnostic"] = th_out

        # Host-Anchored LOFO Phase-Boundary Ranking using EXPLICIT series_id linkage
        if track_name in ("point_defect", "all"):
            lofo_size = fit_eval_ratio_law_oof(sub_x, "host_Ms_over_Tm", "eshelby_r_GPa", "xc_at_pct", "alloy_family")
            lofo_pot = fit_eval_ratio_law_oof(sub_x, "host_Ms_over_Tm", "eshelby_potency_GPa", "xc_at_pct", "alloy_family")
            sub_x_join = sub_x.copy()
            sub_x_join["xc_hat_size"] = lofo_size["oof_df"]["y_pred_oof"].values
            sub_x_join["xc_hat_pot"] = lofo_pot["oof_df"]["y_pred_oof"].values

            # Strict explicit series_id join (zero off-line rows!)
            s_cand = df_s[df_s["series_id"].notna() & df_s["phase_state"].isin(["MT", "STG"])].copy()
            if track_name == "point_defect":
                s_cand = s_cand[s_cand["defect_mechanism"] == "point_defect"]
            mdf_raw = s_cand.merge(
                sub_x_join[
                    [
                        "series_id",
                        "host_formula",
                        "dopant_species",
                        "parent_Ms_K",
                        "host_Ms_over_Tm",
                        "eshelby_r_GPa",
                        "dopant_r_rel_mismatch",
                        "defect_potency_proxy",
                        "xc_hat_size",
                        "xc_hat_pot",
                    ]
                ],
                on="series_id",
                how="inner",
            ).reset_index(drop=True)

            dxs = []
            for _, row in mdf_raw.iterrows():
                hfr = formula_to_atomic_fractions(str(row["host_formula"]))
                sfr = formula_to_atomic_fractions(str(row["formula_raw"]))
                dop = str(row["dopant_species"]).strip()
                dx = max(0.0, round(sfr.get(dop, 0.0) * 100.0 - hfr.get(dop, 0.0) * 100.0, 4))
                dxs.append(dx)
            mdf_raw["dx_atpct"] = dxs
            mdf_raw["dx_over_Ms"] = mdf_raw["dx_atpct"] / mdf_raw["parent_Ms_K"].astype(float)
            mdf_raw["xi_pot_lofo"] = mdf_raw["dx_atpct"] / np.maximum(mdf_raw["xc_hat_pot"].astype(float), 1e-6)
            mdf_raw["xi_size_lofo"] = mdf_raw["dx_atpct"] / np.maximum(mdf_raw["xc_hat_size"].astype(float), 1e-6)

            y_m = (mdf_raw["phase_state"] == "STG").astype(int).values
            fam_m = mdf_raw["alloy_family"].astype(str).values
            logo = LeaveOneGroupOut()
            non_host_mask = mdf_raw["dx_atpct"].values > 1e-6

            rescue_methods: dict[str, Any] = {}

            def _record_rescue(name: str, scores: np.ndarray, preds: np.ndarray | None = None) -> None:
                auc_all = float(roc_auc_score(y_m, scores))
                auc_nh = float(roc_auc_score(y_m[non_host_mask], scores[non_host_mask]))
                entry: dict[str, Any] = {
                    "roc_auc": round(auc_all, 4),
                    "roc_auc_non_host_dx_gt_0": round(auc_nh, 4),
                    "y_true": y_m.tolist(),
                    "y_score": scores.tolist(),
                }
                if preds is not None:
                    tn, fp, fn, tp = confusion_matrix(y_m, preds, labels=[0, 1]).ravel()
                    entry.update(
                        {
                            "macro_f1": round(float(f1_score(y_m, preds, average="macro")), 4),
                            "balanced_accuracy": round(float(balanced_accuracy_score(y_m, preds)), 4),
                            "stg_recall": round(float(tp / max(tp + fn, 1)), 4),
                            "mt_specificity": round(float(tn / max(tn + fp, 1)), 4),
                            "confusion_matrix_TN_FP_FN_TP": [int(tn), int(fp), int(fn), int(tp)],
                        }
                    )
                rescue_methods[name] = entry
                rescue_rows.append(
                    {
                        "track": track_name,
                        "method": name,
                        "n_samples": int(len(mdf_raw)),
                        "n_non_host": int(non_host_mask.sum()),
                        "lofo_roc_auc": entry["roc_auc"],
                        "lofo_roc_auc_dx_gt_0": entry["roc_auc_non_host_dx_gt_0"],
                        "lofo_macro_f1": entry.get("macro_f1"),
                        "lofo_bal_acc": entry.get("balanced_accuracy"),
                        "stg_recall": entry.get("stg_recall"),
                    }
                )

            # Analytical zero-tuning coordinates
            _record_rescue("Eshelby_Potency_xi (xi>=1)", mdf_raw["xi_pot_lofo"].values, (mdf_raw["xi_pot_lofo"].values >= 1.0).astype(int))
            _record_rescue("Eshelby_Size_xi (xi>=1)", mdf_raw["xi_size_lofo"].values, (mdf_raw["xi_size_lofo"].values >= 1.0).astype(int))
            _record_rescue("ZeroParam_dx_over_Ms", mdf_raw["dx_over_Ms"].values)
            _record_rescue("ZeroParam_dx_alone", mdf_raw["dx_atpct"].values)

            # Composition-only & Equal-Input ML Baselines (including exact 3-feature Size-law inputs!)
            ml_feature_sets = [
                ("CompOnly", SAMPLE_FEATS),
                ("EqualInput_Comp+Ms+dx", SAMPLE_FEATS + ["parent_Ms_K", "dx_atpct"]),
                ("EqualInput_Physics4", ["parent_Ms_K", "dx_atpct", "dopant_r_rel_mismatch", "defect_potency_proxy"]),
                ("EqualInput_Exact3_SizeFeats", ["dx_atpct", "host_Ms_over_Tm", "eshelby_r_GPa"]),
            ]
            for fset_name, fcols in ml_feature_sets:
                X_cur = mdf_raw[fcols].astype(float)
                for mshort, est in [
                    ("RF", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=2, class_weight="balanced", random_state=42)),
                    ("GBDT", GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)),
                    ("LogReg", LogisticRegression(max_iter=1000, C=1.0)),
                ]:
                    oof_p = np.zeros(len(mdf_raw))
                    for tr, te in logo.split(X_cur, y_m, fam_m):
                        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", clone(est))])
                        pipe.fit(X_cur.iloc[tr], y_m[tr])
                        oof_p[te] = pipe.predict_proba(X_cur.iloc[te])[:, 1]
                    _record_rescue(f"{fset_name}_{mshort}", oof_p, (oof_p >= 0.5).astype(int))

            track_res["lofo_rescue"] = {
                "n_samples": int(len(mdf_raw)),
                "n_non_host": int(non_host_mask.sum()),
                "n_series": int(mdf_raw["series_id"].nunique()),
                "methods": {k: {mk: mv for mk, mv in v.items() if mk not in ("y_true", "y_score")} for k, v in rescue_methods.items()},
                "_plot_curves": rescue_methods,
            }

        out[track_name] = track_res

    out["_oof_df"] = pd.concat(oof_records, ignore_index=True)
    out["_fold_df"] = pd.DataFrame(fold_rows)
    out["_sens_df"] = pd.DataFrame(sens_rows)
    out["_rescue_df"] = pd.DataFrame(rescue_rows)
    return out


def compute_lofo_shap_association(df_x: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly out-of-fold LOFO SHAP attribution association (no in-sample fit+explain)."""
    sub = df_x[df_x["defect_mechanism"] == "point_defect"].copy().reset_index(drop=True)
    feats = [
        "parent_Ms_K",
        "host_Ms_over_Tm",
        "host_G_mean_GPa",
        "eshelby_potency_GPa",
        "eshelby_r_GPa",
        "dopant_r_rel_mismatch",
        "defect_potency_proxy",
        "host_delta_r",
        "dopant_ea_abs_diff",
        "dopant_G_rel_mismatch",
    ]
    X = sub[feats].astype(float)
    y = sub["xc_at_pct"].astype(float).values
    groups = sub["alloy_family"].astype(str).values
    sv_oof = np.zeros_like(X.values, dtype=float)

    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        est = GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
        est.fit(X.iloc[tr], y[tr])
        explainer = shap.TreeExplainer(est)
        sv_te = np.asarray(explainer.shap_values(X.iloc[te]))
        if sv_te.ndim == 1:
            sv_te = sv_te[None, :]
        sv_oof[te] = sv_te

    rows = []
    for i, f in enumerate(feats):
        mean_abs = float(np.mean(np.abs(sv_oof[:, i])))
        rho = float(spearmanr(X[f].values, sv_oof[:, i]).statistic)
        rows.append(
            {
                "feature": f,
                "lofo_mean_abs_shap": round(mean_abs, 4),
                "lofo_shap_spearman": round(rho, 4),
                "direction": "+" if rho > 0 else "-",
            }
        )
    return pd.DataFrame(rows).sort_values("lofo_mean_abs_shap", ascending=False).reset_index(drop=True)


def make_fig1_extrapolation_ladder(abl_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: 6-tier extrapolation ladder (Track-1 point_defect, RandomForest + TrainMean baseline)."""
    sub = abl_df[(abl_df["track"] == "point_defect") & (abl_df["model"] == "RandomForest")].copy()
    tm = abl_df[(abl_df["track"] == "point_defect") & (abl_df["model"] == "TrainMean")].copy()
    tiers = ["Random 5-Fold", "Formula-Grouped", "Leave-One-Source", "LOSO (System)", "Leave-One-BaseSystem", "LOFO (Family)"]
    tlabels = ["Random\n5-Fold", "Formula\nGrouped", "Leave-One\nSource", "LOSO\n(System)", "Leave-One\nBaseSys", "LOFO\n(Family)"]
    x = np.arange(len(tiers))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Binary MT vs STG Classification
    b = sub[sub["task"] == "MT_vs_STG"].set_index("cv_tier").loc[tiers]
    ax1.plot(x, b["primary_metric"], "o-", color="#0072B2", lw=2.3, ms=7.2, label="ROC-AUC (RF)")
    ax1.plot(x, b["secondary_metric"], "s--", color="#D55E00", lw=2.0, ms=6.2, label="Macro-F1 (RF)")
    ax1.axhline(0.5, color="#666666", ls=":", lw=1.2, label="Random ROC-AUC (0.5)")
    for xi, (auc, f1) in enumerate(zip(b["primary_metric"], b["secondary_metric"])):
        if auc >= f1:
            ao, fo = (0, 8), (0, -15)
        else:
            ao, fo = (0, -15), (12, 8) if xi == len(tiers) - 1 else (0, 9)
        ax1.annotate(f"{auc:.2f}", (xi, auc), textcoords="offset points", xytext=ao, ha="center", fontsize=8.0, color="#0072B2", fontweight="bold")
        ax1.annotate(f"{f1:.2f}", (xi, f1), textcoords="offset points", xytext=fo, ha="center", fontsize=8.0, color="#D55E00")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlabels, fontsize=8.4)
    ax1.set_xlim(-0.4, len(tiers) - 0.6)
    ax1.set_ylim(0.32, 1.03)
    ax1.set_ylabel("Classification Score")
    ax1.set_title("(a) Composition-Only MT vs STG (Track 1, n=266)")
    ax1.grid(axis="y", alpha=0.24)
    ax1.legend(loc="lower left")

    # Panel (b): Regression R^2 across T0_K, Tg_K, Ms_K + LOFO TrainMean reference
    reg_styles = [
        ("Ms_K", "$M_s$ (n=180)", "#009E73", "o-", [(0, 10), (0, 10), (0, -15), (0, -15), (22, 6), (0, 10)]),
        ("T0_K", "$T_0$ (n=95)", "#0072B2", "s-", [(-22, -2), (-18, 7), (24, 10), (0, 10), (-20, -13), (0, -15)]),
        ("Tg_K", "$T_g$ (n=81, 5 non-1Hz)", "#CC79A7", "^--", [(0, -14), (0, -14), (0, 11), (22, 8), (0, 10), (0, -15)]),
    ]
    for task, lbl, col, fmt, offsets in reg_styles:
        r = sub[sub["task"] == task].set_index("cv_tier").loc[tiers]
        ax2.plot(x, r["primary_metric"], fmt, color=col, lw=2.0, ms=5.8, label=lbl)
        for xi, (val, off) in enumerate(zip(r["primary_metric"], offsets)):
            ax2.annotate(
                f"{val:+.2f}",
                (xi, val),
                textcoords="offset points",
                xytext=off,
                ha="center",
                fontsize=7.3,
                color=col,
                fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.75),
            )
    tm_t0 = tm[(tm["task"] == "T0_K") & (tm["cv_tier"] == "LOFO (Family)")]["primary_metric"].iloc[0]
    ax2.axhline(0.0, color="#666666", ls=":", lw=1.2, label="Pooled mean ($R^2=0$)")
    ax2.scatter([5], [tm_t0], marker="x", s=65, color="#333333", lw=1.8, zorder=6, label=f"Fold TrainMean $T_0$ ({tm_t0:+.2f})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tlabels, fontsize=8.4)
    ax2.set_xlim(-0.72, len(tiers) - 0.40)
    ax2.set_ylim(-1.82, 0.96)
    ax2.set_ylabel("Out-of-Fold $R^2$")
    ax2.set_title("(b) Composition-Only Temperature Extrapolation")
    ax2.grid(axis="y", alpha=0.24)
    ax2.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Extrapolation Performance Across Six Progressively Stricter Group-Split Tiers (Track 1)", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_fig2_xc_scaling_and_diagnostic(xc_res: dict[str, Any], df_x: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: (a) Fixed Tier-A Eshelby LOFO parity (consistent model MAE!), (b) Tier-B Diagnostic."""
    oof_all = xc_res["_oof_df"]
    d_all = oof_all[(oof_all["track"] == "all") & (oof_all["law"] == "Eshelby_Homologous_Potency")].copy()
    mae_27_on_plot = float(d_all[d_all["defect_mechanism"] == "point_defect"]["abs_err"].mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.9))

    # Panel (a)
    for fam in sorted(d_all["alloy_family"].unique()):
        sf = d_all[d_all["alloy_family"] == fam]
        pd_m = sf["defect_mechanism"] == "point_defect"
        if pd_m.any():
            ax1.scatter(
                sf.loc[pd_m, "xc_at_pct"],
                sf.loc[pd_m, "y_pred_oof"],
                color=FAMILY_COLORS.get(fam, "#333333"),
                marker=FAMILY_MARKERS.get(fam, "o"),
                s=64,
                edgecolor="white",
                linewidth=0.6,
                label=fam,
                zorder=4,
            )
        if (~pd_m).any():
            ax1.scatter(
                sf.loc[~pd_m, "xc_at_pct"],
                sf.loc[~pd_m, "y_pred_oof"],
                facecolors="none",
                edgecolors=FAMILY_COLORS.get(fam, "#333333"),
                marker=FAMILY_MARKERS.get(fam, "o"),
                s=85,
                linewidth=1.8,
                zorder=5,
            )
    t2_labels = {
        "XC_019": ("Ti-Ni-Cu\n(nanoprecip.)", (1.2, 11.2)),
        "XC_020": ("TiNiCuHfNb\n(dual-phase)", (15.0, 9.6)),
        "XC_029": ("TiZrHfNiCo\n(HEA, STG-like)", (18.2, 13.8)),
    }
    for sid, (txt, pos_xy) in t2_labels.items():
        r = d_all[d_all["series_id"] == sid]
        if not r.empty:
            ax1.annotate(
                txt,
                xy=(float(r["xc_at_pct"].iloc[0]), float(r["y_pred_oof"].iloc[0])),
                xytext=pos_xy,
                textcoords="data",
                fontsize=7.6,
                color="#333333",
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8, shrinkA=2, shrinkB=5),
                zorder=6,
            )

    lim = 25.5
    xx_p = np.linspace(0, lim, 100)
    ax1.plot(xx_p, xx_p, "k--", lw=1.2, alpha=0.75, label="1:1 Parity")
    ax1.fill_between(xx_p, np.maximum(0, xx_p - 2.5), xx_p + 2.5, color="#0072B2", alpha=0.07, label="±2.5 at.% ref. band")
    m_all = xc_res["all"]["tier_a_laws"]["Eshelby_Homologous_Potency"]["alloy_family"]
    m_pd_same = xc_res["point_defect"]["tier_a_laws"]["Eshelby_Homologous_Potency"]["alloy_family"]
    m_pd_size = xc_res["point_defect"]["tier_a_laws"]["Eshelby_Homologous_Size"]["alloy_family"]
    n98 = xc_res["point_defect"]["nested_lofo"]["full_98_search"]
    ax1.text(
        0.03,
        0.96,
        f"Fixed Eshelby Homologous-Potency (LOFO, 6 families)\n"
        f"All (n=30): $R^2$={m_all['r2']:.3f}, MAE={m_all['mae']:.2f} (27 solid pts: {mae_27_on_plot:.2f})\n"
        f"Refit Track-1 (n=27): Potency MAE={m_pd_same['mae']:.2f}, Size-only={m_pd_size['mae']:.2f}\n"
        f"98-law Nested LOFO (n=27): $R^2$={n98['r2']:.3f}, MAE={n98['mae']:.2f}",
        transform=ax1.transAxes,
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.93),
    )
    ax1.set_xlim(-0.6, lim)
    ax1.set_ylim(-2.2, lim)
    ax1.set_xlabel("Experimental $x_c$ (at.%)")
    ax1.set_ylabel("LOFO Predicted $\\hat{x}_c$ (at.%)")
    ax1.set_title("(a) Fixed Tier-A Eshelby-Inspired Scaling Law (LOFO)")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower right", ncol=2, fontsize=6.7, labelspacing=0.25, handletextpad=0.35, columnspacing=0.7)

    # Panel (b): Tier-B Thermodynamic Consistency Diagnostic
    sub_th = df_x.dropna(subset=["thermo_Ms_over_dMs"]).copy()
    for fam in sorted(sub_th["alloy_family"].unique()):
        sf = sub_th[sub_th["alloy_family"] == fam]
        pd_m = sf["defect_mechanism"] == "point_defect"
        if pd_m.any():
            ax2.scatter(
                sf.loc[pd_m, "thermo_Ms_over_dMs"],
                sf.loc[pd_m, "xc_at_pct"],
                color=FAMILY_COLORS.get(fam, "#333333"),
                marker=FAMILY_MARKERS.get(fam, "o"),
                s=64,
                edgecolor="white",
                linewidth=0.6,
                label=fam,
                zorder=4,
            )
        if (~pd_m).any():
            ax2.scatter(
                sf.loc[~pd_m, "thermo_Ms_over_dMs"],
                sf.loc[~pd_m, "xc_at_pct"],
                facecolors="none",
                edgecolors=FAMILY_COLORS.get(fam, "#333333"),
                marker=FAMILY_MARKERS.get(fam, "o"),
                s=85,
                linewidth=1.8,
                zorder=5,
            )
    th = xc_res["all"]["tier_b_thermodynamic_diagnostic"]
    th_f = th["alloy_family"]
    k_val = th_f["k_full"]
    xx = np.linspace(0, 31, 100)
    ax2.plot(xx, k_val * xx, "-", color="#D55E00", lw=2.0, label=f"OLS $k={k_val:.2f}$\n(uses $|dM_s/dx|$)")
    ax2.fill_between(
        xx,
        (th_f["k_fold_mean"] - th_f["k_fold_std"]) * xx,
        (th_f["k_fold_mean"] + th_f["k_fold_std"]) * xx,
        color="#D55E00",
        alpha=0.14,
        label="6-fold slope SD",
    )
    ax2.text(
        0.03,
        0.96,
        f"Tier-B Diagnostic Consistency (n={th['n_series']}, uses $|dM_s/dx|$)\n"
        f"LOFO $R^2$={th_f['r2']:.3f}, MAE={th_f['mae']:.2f} at.% (Track-1: $R^2$={xc_res['point_defect']['tier_b_thermodynamic_diagnostic']['alloy_family']['r2']:.3f})\n"
        f"Per-series $q_i = x_c|dM_s/dx|/M_s$: med={th['q_i_median']:.2f}, IQR={th['q_i_iqr'][0]:.2f}–{th['q_i_iqr'][1]:.2f}\n"
        f"(Range {th['q_i_min_max'][0]:.2f}–{th['q_i_min_max'][1]:.2f}; {th['n_q_gt_1']} series $q_i>1$)",
        transform=ax2.transAxes,
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.93),
    )
    ax2.set_xlim(-0.6, 31.5)
    ax2.set_ylim(-0.8, 24.5)
    ax2.set_xlabel("Experimental Ratio $M_s^{\\mathrm{host}} / |dM_s/dx|$ (at.%)")
    ax2.set_ylabel("Experimental $x_c$ (at.%)")
    ax2.set_title("(b) Tier-B Diagnostic Consistency Check (Not Zero-Exp.)")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="lower right", fontsize=7.4)

    fig.suptitle("Critical Defect Concentration ($x_c$) Scaling & Thermodynamic Consistency Across Six Families", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_fig3_equal_input_rescue_and_shap(xc_res: dict[str, Any], shap_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: (a) Equal-input LOFO phase ranking along explicit series_id paths, (b) Out-of-fold LOFO SHAP."""
    curves = xc_res["point_defect"]["lofo_rescue"]["_plot_curves"]
    n_s = xc_res["point_defect"]["lofo_rescue"]["n_samples"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

    # Panel (a): Head-to-head LOFO ROC curves (primary Size-only xi + strict equal-input 3-feat LogReg + controls)
    styles = [
        ("Eshelby_Size_xi (xi>=1)", "Eshelby Size $\\hat{\\xi}\\geq 1$ (LOFO $x_c$-fit, no label fit)", "#0072B2", "-", 2.5),
        ("EqualInput_Exact3_SizeFeats_LogReg", "Strict equal-input 3-feat LogReg", "#009E73", "--", 2.0),
        ("ZeroParam_dx_over_Ms", "Baseline: $\\Delta x / M_s^{\\mathrm{host}}$", "#56B4E9", "-.", 1.9),
        ("EqualInput_Comp+Ms+dx_GBDT", "Baseline: Comp+$M_s$+$\\Delta x$ GBDT", "#E69F00", ":", 1.9),
        ("ZeroParam_dx_alone", "Baseline: $\\Delta x$ alone", "#CC79A7", (0, (1, 1)), 1.7),
        ("CompOnly_RF", "Composition-only RF (no host $M_s$)", "#D55E00", (0, (3, 1, 1, 1)), 1.7),
    ]
    for key, lbl, col, ls, lw in styles:
        yt = np.array(curves[key]["y_true"])
        ys = np.array(curves[key]["y_score"])
        fpr, tpr, _ = roc_curve(yt, ys)
        auc = curves[key]["roc_auc"]
        ax1.plot(fpr, tpr, ls=ls, color=col, lw=lw, label=f"{lbl} ({auc:.3f})")
    ax1.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.55)
    ax1.set_xlabel("False Positive Rate (MT misclassified as STG)")
    ax1.set_ylabel("True Positive Rate (STG Recall)")
    ax1.set_title(f"(a) LOFO Phase Ranking Along Doping Paths (n={n_s})")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower right", fontsize=7.2)

    # Panel (b): Strictly Out-of-Fold LOFO SHAP Attribution Association
    top = shap_df.head(8).iloc[::-1]
    colors = ["#0072B2" if d == "+" else "#D55E00" for d in top["direction"]]
    nice_names = {
        "parent_Ms_K": "Host $M_s^{\\mathrm{host}}$",
        "host_Ms_over_Tm": "Homologous $M_s^{\\mathrm{host}}/T_m$",
        "host_G_mean_GPa": "Host shear proxy $G_{\\mathrm{host}}$",
        "eshelby_potency_GPa": "Eshelby $G_{\\mathrm{host}} \\cdot P_{\\mathrm{def}}$",
        "eshelby_r_GPa": "Eshelby size $G_{\\mathrm{host}} \\cdot \\delta r$",
        "dopant_r_rel_mismatch": "Dopant size misfit $\\delta r$",
        "defect_potency_proxy": "Defect potency $P_{\\mathrm{def}}$",
        "host_delta_r": "Host pre-disorder $\\delta r_{\\mathrm{host}}$",
        "dopant_ea_abs_diff": "Dopant $|\\Delta(e/a)|$",
        "dopant_G_rel_mismatch": "Dopant modulus misfit $\\delta G$",
    }
    ylabels = [nice_names.get(f, f) for f in top["feature"]]
    bars = ax2.barh(range(len(top)), top["lofo_mean_abs_shap"], color=colors, alpha=0.88, edgecolor="white")
    for bar, (_, r) in zip(bars, top.iterrows()):
        d_sym = "+" if r["direction"] == "+" else "\u2212"
        sign_lbl = f"{d_sym} ($\\rho={r['lofo_shap_spearman']:+.2f}$)"
        ax2.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2, sign_lbl, va="center", fontsize=8.1, color="#222222")
    ax2.set_yticks(range(len(top)))
    ax2.set_yticklabels(ylabels)
    ax2.set_xlim(0, top["lofo_mean_abs_shap"].max() * 1.48)
    ax2.set_xlabel("Out-of-Fold LOFO Mean |SHAP| on $x_c$ (at.%)")
    ax2.set_title("(b) LOFO SHAP Attribution Association (Track 1, n=27)")
    ax2.grid(axis="x", alpha=0.22)
    from matplotlib.patches import Patch
    ax2.legend(
        handles=[
            Patch(facecolor="#0072B2", label="Positive SHAP assoc. (+)"),
            Patch(facecolor="#D55E00", label="Negative SHAP assoc. (\u2212)"),
        ],
        loc="lower right",
        fontsize=8.0,
    )

    fig.suptitle("Host-Anchored Cross-Family (LOFO) Phase Ranking and Out-of-Fold SHAP Attribution", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_fig4_t0_diagnostics(df_s: pd.DataFrame, df_x: pd.DataFrame, out_path: Path) -> None:
    """Figure 4: Family T0 separation and exploratory cross-family T0(xc) vs electronegativity (reporting within-family r!)."""
    t0_pd = df_s[(df_s["defect_mechanism"] == "point_defect") & df_s["T0_K"].notna()].copy()
    fam_order = t0_pd.groupby("alloy_family")["T0_K"].median().sort_values().index.tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7))

    # Panel (a)
    data_list = [t0_pd[t0_pd["alloy_family"] == f]["T0_K"].values for f in fam_order]
    bp = ax1.boxplot(data_list, patch_artist=True, widths=0.55, showfliers=False)
    for patch, f in zip(bp["boxes"], fam_order):
        patch.set_facecolor(FAMILY_COLORS.get(f, "#888888"))
        patch.set_alpha(0.35)
        patch.set_edgecolor(FAMILY_COLORS.get(f, "#333333"))
    for idx, f in enumerate(fam_order, start=1):
        vals = t0_pd[t0_pd["alloy_family"] == f]["T0_K"].values
        jitter = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else [0.0]
        ax1.scatter(idx + np.array(jitter), vals, color=FAMILY_COLORS.get(f, "#333333"), s=28, alpha=0.85, zorder=4)
    ax1.set_xticks(range(1, len(fam_order) + 1))
    ax1.set_xticklabels([f"{f}\n(n={len(d)})" for f, d in zip(fam_order, data_list)], rotation=35, ha="right", fontsize=8.0)
    ax1.set_ylabel("Vogel–Fulcher Freezing Temperature $T_0$ (K)")
    ax1.set_title("(a) $T_0$ Separation Across Families (Track 1, n=95)")
    ax1.grid(axis="y", alpha=0.22)

    # Panel (b): Exploratory correlation with explicit within-family de-meaned r
    t0x = df_x.dropna(subset=["T0_at_xc_K"]).copy()
    for fam in sorted(t0x["alloy_family"].unique()):
        sf = t0x[t0x["alloy_family"] == fam]
        ax2.scatter(
            sf["host_chi_mean"],
            sf["T0_at_xc_K"],
            color=FAMILY_COLORS.get(fam, "#333333"),
            marker=FAMILY_MARKERS.get(fam, "o"),
            s=64,
            edgecolor="white",
            linewidth=0.6,
            label=fam,
            zorder=4,
        )
    coef = np.polyfit(t0x["host_chi_mean"], t0x["T0_at_xc_K"], 1)
    xx = np.linspace(t0x["host_chi_mean"].min() - 0.03, t0x["host_chi_mean"].max() + 0.03, 100)
    ax2.plot(xx, coef[0] * xx + coef[1], "k--", lw=1.3, alpha=0.7)
    rp = float(pearsonr(t0x["host_chi_mean"], t0x["T0_at_xc_K"]).statistic)
    rs = float(spearmanr(t0x["host_chi_mean"], t0x["T0_at_xc_K"]).statistic)
    # Within-family demeaned correlation for cross-family confounding transparency
    x_dm = t0x["host_chi_mean"] - t0x.groupby("alloy_family")["host_chi_mean"].transform("mean")
    y_dm = t0x["T0_at_xc_K"] - t0x.groupby("alloy_family")["T0_at_xc_K"].transform("mean")
    r_within = float(pearsonr(x_dm, y_dm).statistic)
    ax2.text(
        0.04,
        0.96,
        f"n = {len(t0x)} series (6 families; 2 Track-2 incl.)\n"
        f"Pooled: Pearson $r={rp:+.3f}$, Spearman $\\rho={rs:+.3f}$\n"
        f"Within-family de-meaned $r={r_within:+.3f}$ (family-driven)",
        transform=ax2.transAxes,
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )
    ax2.set_ylim(115, 365)
    ax2.set_xlabel("Host Mean Pauling Electronegativity $\\bar{\\chi}_{\\mathrm{host}}$")
    ax2.set_ylabel("Near-Boundary Measured $T_0$ (K)")
    ax2.set_title("(b) Exploratory Cross-Family Correlation of Near-Boundary $T_0$")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="lower right", fontsize=7.6, ncol=2)

    fig.suptitle("Vogel–Fulcher Freezing Temperature ($T_0$) Diagnostics Across Metallic Alloy Families", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_fig5_elastocaloric_stratified(df_e: pd.DataFrame, df_s: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Figure 5: (a) Window vs strain with honest size legend, (b) Stress hysteresis STRATIFIED by compression vs tension + exact ECE_055 FIB micropillar label."""
    em = df_e.merge(
        df_s[["sample_id", "alloy_family", "alloy_system", "formula_raw", "phase_state", "defect_mechanism"]],
        on="sample_id",
        how="left",
    )
    phase_colors = {
        "MT": "#0072B2",
        "Crossover": "#D55E00",
        "STG": "#009E73",
        "Parent": "#CC79A7",
        "Premartensite": "#E69F00",
    }
    phase_markers = {"MT": "s", "Crossover": "D", "STG": "o", "Parent": "^", "Premartensite": "v"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))

    # Panel (a): Window vs Recoverable Strain (separate filled = Delta T_ad measured vs open = unmeasured)
    sub_a = em.dropna(subset=["ece_window_width_K", "recoverable_strain_pct"]).copy()
    for ph in ["MT", "Crossover", "STG", "Parent", "Premartensite"]:
        sp = sub_a[sub_a["phase_state"] == ph]
        if sp.empty:
            continue
        meas = sp["delta_T_ad_max_K"].notna()
        zord = 6 if ph == "Parent" else 4
        if meas.any():
            sizes = 48.0 + 14.0 * sp.loc[meas, "delta_T_ad_max_K"].values
            ax1.scatter(
                sp.loc[meas, "ece_window_width_K"],
                sp.loc[meas, "recoverable_strain_pct"],
                s=sizes,
                color=phase_colors[ph],
                marker=phase_markers[ph],
                edgecolor="white",
                linewidth=0.8,
                alpha=0.90,
                label=f"{ph} (n={len(sp)})",
                zorder=zord,
            )
        if (~meas).any():
            lbl = f"{ph} (n={len(sp)})" if not meas.any() else None
            ax1.scatter(
                sp.loc[~meas, "ece_window_width_K"],
                sp.loc[~meas, "recoverable_strain_pct"],
                s=62,
                facecolors="none",
                edgecolors=phase_colors[ph],
                marker=phase_markers[ph],
                linewidth=1.5,
                alpha=0.92,
                label=lbl,
                zorder=zord,
            )
    ax1.set_xlim(10, 385)
    ax1.set_ylim(0, 17.8)
    ax1.set_xlabel("Reported Operating Window Width $\\Delta T_{\\mathrm{win}}$ (K)")
    ax1.set_ylabel("Recoverable Strain $\\varepsilon_{\\mathrm{rec}}$ (%)")
    ax1.set_title("(a) Operating Window vs Recoverable Strain (n=30)")
    ax1.text(
        0.97,
        0.04,
        "Filled (11/30): $|\\Delta T_{\\mathrm{ad}}|$ measured\n(size=$48+14|\\Delta T_{\\mathrm{ad}}|$)\nOpen (19/30): window-only\n(ECE_007 & ECE_031 coincide at 200 K, 4%)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD", alpha=0.90),
    )
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper left", fontsize=7.8, markerscale=0.72, labelspacing=0.62, borderpad=0.45)

    # Panel (b): Stress Hysteresis STRATIFIED by test_mode (Compression vs Tension)
    sub_b = em.dropna(subset=["hysteresis_stress_MPa"]).copy()
    sub_b = sub_b[sub_b["phase_state"].isin(["MT", "Crossover", "STG"]) & sub_b["test_mode"].isin(["compression", "tension"])].copy()
    cat_specs = [
        ("MT", "compression", "MT\nComp."),
        ("MT", "tension", "MT\nTens."),
        ("Crossover", "compression", "Cross.\nComp."),
        ("Crossover", "tension", "Cross.\nTens."),
        ("STG", "compression", "STG\nComp."),
        ("STG", "tension", "STG\nTens."),
    ]
    y_cap = 540.0
    x_ticks, x_labels, plot_data, plot_cols = [], [], [], []
    pos = 1
    for ph, mode, short_lbl in cat_specs:
        grp = sub_b[(sub_b["phase_state"] == ph) & (sub_b["test_mode"] == mode)]
        if grp.empty:
            continue
        vals = grp["hysteresis_stress_MPa"].values
        plot_data.append(vals)
        plot_cols.append(phase_colors[ph])
        x_ticks.append(pos)
        x_labels.append(f"{short_lbl}\nn={len(vals)}\nmed={np.median(vals):.0f}")
        pos += 1

    bp = ax2.boxplot(plot_data, positions=x_ticks, patch_artist=True, widths=0.52, showfliers=False)
    for patch, col in zip(bp["boxes"], plot_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.30)
        patch.set_edgecolor(col)

    for idx, (vals, col) in enumerate(zip(plot_data, plot_cols), start=1):
        in_v = vals[vals <= y_cap]
        hi_v = vals[vals > y_cap]
        jitter = np.linspace(-0.14, 0.14, len(in_v)) if len(in_v) > 1 else [0.0]
        if len(in_v) > 0:
            ax2.scatter(idx + np.array(jitter), in_v, color=col, s=34, alpha=0.88, zorder=4)
        if len(hi_v) > 0:
            ax2.annotate(
                f"\u2191 {hi_v.max():.0f} MPa\n(ECE_055 FIB\nmicropillar)",
                xy=(idx, y_cap - 4),
                xytext=(idx + 0.50, y_cap - 72),
                fontsize=7.5,
                color=col,
                fontweight="bold",
                ha="left",
                arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
            )
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels(x_labels, fontsize=7.9)
    ax2.set_ylim(-20, y_cap + 25)
    ax2.set_ylabel("Stress Hysteresis $\\Delta\\sigma_{\\mathrm{hys}}$ (MPa)")
    ax2.set_title("(b) Stress Hysteresis Stratified by Loading Mode")
    ax2.grid(axis="y", alpha=0.22)

    fig.suptitle("Elastocaloric & Superelastic Property Landscape Across Curated StrainGlassDB (55 Records, 26 Papers)", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    summary_rows = []
    for metric in ["ece_window_width_K", "delta_T_ad_max_K", "hysteresis_stress_MPa", "hysteresis_energy_MJ_m3", "recoverable_strain_pct"]:
        for (ph, mode), grp in em.dropna(subset=[metric]).groupby(["phase_state", "test_mode"]):
            summary_rows.append(
                {
                    "metric": metric,
                    "phase_state": ph,
                    "test_mode": mode,
                    "n": int(len(grp)),
                    "median": round(float(grp[metric].median()), 3),
                    "mean": round(float(grp[metric].mean()), 3),
                    "min": round(float(grp[metric].min()), 3),
                    "max": round(float(grp[metric].max()), 3),
                }
            )
    return pd.DataFrame(summary_rows)


def main() -> None:
    _set_pub_style()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_s = pd.read_csv(PROC_DIR / "samples_features.csv")
    df_x = pd.read_csv(PROC_DIR / "systems_xc_features.csv")
    df_e = pd.read_csv(CURATED_DIR / "elastocaloric.csv")
    df_s["canon_comp"] = df_s["formula_raw"].map(_canon_comp)

    # 1. Six-tier extrapolation ladder
    abl_df = run_six_tier_extrapolation_ladder(df_s)
    abl_df.to_csv(RES_DIR / "week3_leakage_ablation.csv", index=False)

    # 2. Universal x_c scaling, nested LOFO, leverage sensitivity, Tier-B diagnostics & equal-input rescue
    xc_res = run_xc_scaling_sensitivity_and_rescue(df_s, df_x)
    xc_res["_oof_df"].to_csv(RES_DIR / "week3_xc_oof_predictions.csv", index=False)
    xc_res["_fold_df"].to_csv(RES_DIR / "week3_xc_fold_stability.csv", index=False)
    xc_res["_sens_df"].to_csv(RES_DIR / "week3_xc_leverage_sensitivity.csv", index=False)
    xc_res["_rescue_df"].to_csv(RES_DIR / "week3_lofo_rescue_comparison.csv", index=False)

    # 3. Out-of-fold LOFO SHAP attribution association
    shap_df = compute_lofo_shap_association(df_x)
    shap_df.to_csv(RES_DIR / "week3_xc_shap_monotonicity.csv", index=False)

    # 4. Generate 5 benchmark and diagnostic figures
    make_fig1_extrapolation_ladder(abl_df, FIG_DIR / "fig1_leakage_ablation.png")
    make_fig2_xc_scaling_and_diagnostic(xc_res, df_x, FIG_DIR / "fig2_xc_universal_scaling.png")
    make_fig3_equal_input_rescue_and_shap(xc_res, shap_df, FIG_DIR / "fig3_lofo_rescue_and_shap.png")
    make_fig4_t0_diagnostics(df_s, df_x, FIG_DIR / "fig4_t0_family_diagnostics.png")
    ece_df = make_fig5_elastocaloric_stratified(df_e, df_s, FIG_DIR / "fig5_elastocaloric_tradeoff.png")
    ece_df.to_csv(RES_DIR / "week3_ece_summary.csv", index=False)

    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items() if not str(k).startswith("_")}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return obj

    master = {
        "dataset_summary": {
            "sources_rows": 157,
            "sources_unique_dois": 156,
            "sources_extracted": 107,
            "samples_total": int(len(df_s)),
            "samples_point_defect": int((df_s["defect_mechanism"] == "point_defect").sum()),
            "systems_xc_total": int(len(df_x)),
            "systems_xc_point_defect": int((df_x["defect_mechanism"] == "point_defect").sum()),
            "systems_xc_core_vf_clean": int(xc_res["core_vf_clean"]["n_series"]),
            "elastocaloric_total": int(len(df_e)),
            "h_mix_coverage_min": float(df_s["H_mix_coverage"].min()),
        },
        "xc_scaling_and_rescue": _clean(xc_res),
        "lofo_shap_association": shap_df.to_dict(orient="records"),
        "figures": [
            "results/figures/fig1_leakage_ablation.png",
            "results/figures/fig2_xc_universal_scaling.png",
            "results/figures/fig3_lofo_rescue_and_shap.png",
            "results/figures/fig4_t0_family_diagnostics.png",
            "results/figures/fig5_elastocaloric_tradeoff.png",
        ],
    }
    (RES_DIR / "week3_master_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(master["dataset_summary"], indent=2))
    print("\n=== Equal-Input LOFO Rescue (Track-1, explicit series_id) ===")
    print(xc_res["_rescue_df"][xc_res["_rescue_df"]["track"] == "point_defect"].to_string(index=False))
    print("\n=== High-Ms Leverage Sensitivity (Track-1 & All) ===")
    print(xc_res["_sens_df"][xc_res["_sens_df"]["track"].isin(["point_defect", "all"])].to_string(index=False))
    print(f"\n=== Core-VF (N={xc_res['core_vf_clean']['n_series']}) vs Track-1 (N={xc_res['point_defect']['n_series']}) vs All (N={xc_res['all']['n_series']}) Fixed & Nested LOFO ===")
    for tk in ("core_vf_clean", "point_defect", "all"):
        tr = xc_res[tk]
        s_sz = tr["tier_a_laws"]["Eshelby_Homologous_Size"]["alloy_family"]
        s_pt = tr["tier_a_laws"]["Eshelby_Homologous_Potency"]["alloy_family"]
        ens = tr["tier_a_3law_ensemble_lofo"]
        n98 = tr["nested_lofo"]["full_98_search"]
        nr5 = tr["nested_lofo"]["named_5_physical_ratios"]
        nr20 = tr["nested_lofo"]["ordered_20_ratio_pool"]
        print(
            f"  {tk:14s} (n={tr['n_series']:2d}): Size MAE={s_sz['mae']:.2f}/R2={s_sz['r2']:.3f} | "
            f"Pot MAE={s_pt['mae']:.2f}/R2={s_pt['r2']:.3f} | "
            f"3-Law Ens MAE={ens['mae']:.2f}/R2={ens['r2']:.3f}/Q90={ens['oof_q90_abs_err']:.2f} | "
            f"Nested-5Named R2={nr5['r2']:.3f} | Nested-20R R2={nr20['r2']:.3f} | Nested-98 R2={n98['r2']:.3f}"
        )


if __name__ == "__main__":
    main()
