"""Leak-free Leave-One-System-Out (LOSO) CV, SHAP attribution, and symbolic scaling-law discovery."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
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
    root_mean_squared_error,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class LosoRegressionResult:
    model_name: str
    group_col: str
    target_col: str
    n_samples: int
    n_groups: int
    mae: float
    rmse: float
    r2: float
    spearman_r: float
    oof_predictions: pd.DataFrame
    per_group_metrics: pd.DataFrame
    shap_mean_abs: dict[str, float]


@dataclass
class LosoClassificationResult:
    model_name: str
    group_col: str
    target_col: str
    n_samples: int
    n_groups: int
    macro_f1: float
    balanced_accuracy: float
    labels: list[str]
    confusion_matrix: list[list[int]]
    per_group_metrics: pd.DataFrame
    roc_auc: float | None = None


def default_regressors(random_state: int = 42) -> dict[str, Any]:
    models: dict[str, Any] = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=2, random_state=random_state
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=random_state
        ),
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=random_state,
            verbosity=0,
        )
    except Exception:
        pass
    return models


def default_classifiers(random_state: int = 42) -> dict[str, Any]:
    models: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=2, class_weight="balanced", random_state=random_state
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=random_state
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=random_state,
            verbosity=0,
            eval_metric="mlogloss",
        )
    except Exception:
        pass
    return models


def _import_shap_headless() -> Any:
    """Import shap without triggering matplotlib cache writes in strict read-only/no-tmp sandboxes."""
    if "shap" in sys.modules or "matplotlib" in sys.modules:
        import shap as shap_mod

        return shap_mod
    blocked = ("matplotlib", "matplotlib.pyplot")
    for name in blocked:
        sys.modules[name] = None  # type: ignore[assignment]
    try:
        import shap as shap_mod

        return shap_mod
    finally:
        for name in blocked:
            if sys.modules.get(name) is None:
                sys.modules.pop(name, None)


def run_loso_regression(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str,
    models: dict[str, Any] | None = None,
    compute_shap: bool = True,
    comp_col: str | None = None,
) -> list[LosoRegressionResult]:
    """Run strict Leave-One-Group-Out regression with preprocessing fit strictly inside each fold.

    If comp_col is provided, any training row sharing an identical canonical composition with
    the held-out test fold is excluded from training to guarantee zero compositional overlap.
    """
    sub = df.dropna(subset=[target_col, group_col]).copy().reset_index(drop=True)
    groups = sub[group_col].astype(str).values
    comps = sub[comp_col].astype(str).values if (comp_col and comp_col in sub.columns) else None
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(f"Need >=3 distinct groups in '{group_col}' for LOSO CV; got {len(unique_groups)}")

    X = sub[feature_cols].astype(float)
    y = sub[target_col].astype(float).values
    logo = LeaveOneGroupOut()
    models = models or default_regressors()
    results: list[LosoRegressionResult] = []
    shap_mod = None
    if compute_shap:
        shap_mod = _import_shap_headless()  # headless lazy import safe in read-only/no-tmp sandboxes

    for name, est in models.items():
        oof = np.full(len(sub), np.nan, dtype=float)
        shap_accum = np.zeros(len(feature_cols), dtype=float)
        shap_folds = 0

        for train_idx, test_idx in logo.split(X, y, groups):
            if comps is not None:
                te_comps = set(comps[test_idx])
                train_idx = np.array([i for i in train_idx if comps[i] not in te_comps], dtype=int)
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", clone(est)),
                ]
            )
            pipe.fit(X.iloc[train_idx], y[train_idx])
            oof[test_idx] = pipe.predict(X.iloc[test_idx])

            if compute_shap:
                X_tr_proc = pipe[:-1].transform(X.iloc[train_idx])
                X_te_proc = pipe[:-1].transform(X.iloc[test_idx])
                fitted_model = pipe.named_steps["model"]
                try:
                    if isinstance(fitted_model, Ridge):
                        explainer = shap_mod.LinearExplainer(fitted_model, X_tr_proc)
                        sv = explainer.shap_values(X_te_proc)
                    else:
                        explainer = shap_mod.TreeExplainer(fitted_model)
                        sv = explainer.shap_values(X_te_proc)
                    sv_arr = np.asarray(sv)
                    if sv_arr.ndim == 1:
                        sv_arr = sv_arr[None, :]
                    shap_accum += np.mean(np.abs(sv_arr), axis=0)
                    shap_folds += 1
                except Exception:
                    pass

        oof_df = pd.DataFrame(
            {
                group_col: groups,
                "y_true": y,
                "y_pred": oof,
                "abs_err": np.abs(y - oof),
            }
        )
        per_grp = (
            oof_df.groupby(group_col, as_index=False)
            .agg(n=("y_true", "count"), mae=("abs_err", "mean"), rmse=("abs_err", lambda s: float(np.sqrt(np.mean(s**2)))))
            .sort_values("mae", ascending=True)
        )
        rho = float(spearmanr(y, oof).statistic) if len(y) >= 3 and np.std(oof) > 0 else float("nan")
        shap_dict = (
            {col: float(val / shap_folds) for col, val in zip(feature_cols, shap_accum)}
            if shap_folds > 0
            else {}
        )
        results.append(
            LosoRegressionResult(
                model_name=name,
                group_col=group_col,
                target_col=target_col,
                n_samples=len(sub),
                n_groups=len(unique_groups),
                mae=float(mean_absolute_error(y, oof)),
                rmse=float(root_mean_squared_error(y, oof)),
                r2=float(r2_score(y, oof)),
                spearman_r=rho,
                oof_predictions=oof_df,
                per_group_metrics=per_grp,
                shap_mean_abs=dict(sorted(shap_dict.items(), key=lambda kv: kv[1], reverse=True)),
            )
        )
    return results


def run_loso_classification(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str,
    models: dict[str, Any] | None = None,
    comp_col: str | None = None,
) -> list[LosoClassificationResult]:
    """Run strict Leave-One-Group-Out phase-state classification."""
    sub = df.dropna(subset=[target_col, group_col]).copy().reset_index(drop=True)
    groups = sub[group_col].astype(str).values
    comps = sub[comp_col].astype(str).values if (comp_col and comp_col in sub.columns) else None
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(f"Need >=3 distinct groups in '{group_col}' for LOSO CV; got {len(unique_groups)}")

    labels = sorted(sub[target_col].astype(str).unique().tolist())
    label_to_int = {lbl: i for i, lbl in enumerate(labels)}
    y = np.array([label_to_int[v] for v in sub[target_col].astype(str)], dtype=int)
    X = sub[feature_cols].astype(float)

    logo = LeaveOneGroupOut()
    models = models or default_classifiers()
    results: list[LosoClassificationResult] = []

    for name, est in models.items():
        oof = np.full(len(sub), -1, dtype=int)
        oof_prob_pos = np.full(len(sub), np.nan, dtype=float)
        for train_idx, test_idx in logo.split(X, y, groups):
            if comps is not None:
                te_comps = set(comps[test_idx])
                train_idx = np.array([i for i in train_idx if comps[i] not in te_comps], dtype=int)
            # Skip fold if training fold misses a class (rare in tiny datasets; record gracefully)
            present_classes = np.unique(y[train_idx])
            if len(present_classes) < 2:
                oof[test_idx] = present_classes[0]
                if len(labels) == 2:
                    oof_prob_pos[test_idx] = float(present_classes[0] == 1)
                continue
            # Remap training classes to 0..K-1 for XGBoost compatibility
            tr_map = {c: idx for idx, c in enumerate(present_classes)}
            inv_map = {idx: c for c, idx in tr_map.items()}
            y_tr = np.array([tr_map[c] for c in y[train_idx]], dtype=int)

            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", clone(est)),
                ]
            )
            pipe.fit(X.iloc[train_idx], y_tr)
            preds_local = pipe.predict(X.iloc[test_idx])
            oof[test_idx] = np.array([inv_map[int(p)] for p in preds_local], dtype=int)
            if len(labels) == 2 and hasattr(pipe, "predict_proba"):
                probs = pipe.predict_proba(X.iloc[test_idx])
                if 1 in tr_map:
                    oof_prob_pos[test_idx] = probs[:, tr_map[1]]

        cm = confusion_matrix(y, oof, labels=list(range(len(labels)))).tolist()
        oof_df = pd.DataFrame({group_col: groups, "correct": (y == oof).astype(float)})
        per_grp = oof_df.groupby(group_col, as_index=False).agg(n=("correct", "count"), accuracy=("correct", "mean"))
        auc_val: float | None = None
        if len(labels) == 2 and np.all(np.isfinite(oof_prob_pos)):
            auc_val = float(roc_auc_score(y, oof_prob_pos))
        results.append(
            LosoClassificationResult(
                model_name=name,
                group_col=group_col,
                target_col=target_col,
                n_samples=len(sub),
                n_groups=len(unique_groups),
                macro_f1=float(f1_score(y, oof, average="macro", zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(y, oof)),
                labels=labels,
                confusion_matrix=cm,
                per_group_metrics=per_grp,
                roc_auc=auc_val,
            )
        )
    return results


def _fit_ratio_profile(xn: np.ndarray, xd: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exact 1D profile least-squares fit for y = a * x_num / (x_den + c), c >= 0.

    For any candidate offset c >= 0, the optimal scale a*(c) has an exact closed form:
        a*(c) = (z(c) . y) / (z(c) . z(c)),  z(c) = x_num / (x_den + c).
    Scanning a dense log-grid + c=0 followed by bounded Brent refinement finds the
    bounded 1D profile optimum over c in [0, 1e4 * median(x_den)] without Nelder-Mead traps.
    """
    xd_med = float(np.median(xd)) if len(xd) > 0 and np.median(xd) > 0 else 1.0
    c_grid = np.concatenate(([0.0], np.geomspace(1e-4 * xd_med, 1e4 * xd_med, 250)))

    def _a_and_mse(c_val: float) -> tuple[float, float]:
        denom = np.maximum(xd + c_val, 1e-12)
        z = xn / denom
        zz = float(np.dot(z, z))
        if zz <= 1e-24:
            return 0.0, float(np.mean(y**2))
        a_opt = float(np.dot(z, y) / zz)
        mse = float(np.mean((y - a_opt * z) ** 2))
        return a_opt, mse

    mses = np.array([_a_and_mse(float(c))[1] for c in c_grid])
    best_i = int(np.argmin(mses))
    best_c = float(c_grid[best_i])

    # Bounded Brent refinement around the best grid bracket
    lo = float(c_grid[max(0, best_i - 1)])
    hi = float(c_grid[min(len(c_grid) - 1, best_i + 1)])
    if hi > lo:
        res = minimize_scalar(lambda cv: _a_and_mse(float(cv))[1], bounds=(lo, hi), method="bounded")
        if res.success and float(res.fun) <= float(mses[best_i]):
            best_c = float(res.x)

    best_a, _ = _a_and_mse(best_c)
    return float(best_a), float(best_c)


def discover_symbolic_scaling_laws(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str,
    top_k: int = 8,
    allowed_families: set[str] | None = None,
) -> pd.DataFrame:
    """Search compact analytical scaling laws (linear, power-law, rational-ratio) ranked strictly by LOSO MAE.

    Evaluates every candidate formula inside LeaveOneGroupOut so no equation is selected on in-sample fit alone.
    Uses bounded 1D profile optimization over c in [0, 1e4 * median(x_den)] for ratio_2d laws to prevent Nelder-Mead local minima.
    """
    sub = df.dropna(subset=[target_col, group_col]).copy().reset_index(drop=True)
    y = sub[target_col].astype(float).values
    groups = sub[group_col].astype(str).values
    logo = LeaveOneGroupOut()
    fams = allowed_families or {"linear_1d", "power_1d", "power_2d", "ratio_2d", "linear_2d"}

    # Keep only complete positive/usable features
    valid_feats = [c for c in feature_cols if sub[c].notna().all() and np.std(sub[c].values) > 1e-12]
    candidates: list[dict[str, Any]] = []

    def _eval_oof(y_pred: np.ndarray) -> tuple[float, float, float]:
        return (
            float(mean_absolute_error(y, y_pred)),
            float(root_mean_squared_error(y, y_pred)),
            float(r2_score(y, y_pred)),
        )

    # 1. Single-feature linear: y = a * x + b (complexity 3)
    if "linear_1d" in fams:
        for f1 in valid_feats:
            x1 = sub[f1].values.astype(float)
            oof = np.zeros_like(y)
            for tr, te in logo.split(x1, y, groups):
                coef = np.polyfit(x1[tr], y[tr], 1)
                oof[te] = coef[0] * x1[te] + coef[1]
            full_coef = np.polyfit(x1, y, 1)
            mae, rmse, r2 = _eval_oof(oof)
            candidates.append(
                {
                    "family": "linear_1d",
                    "complexity": 3,
                    "features": (f1,),
                    "expression": f"{target_col} = {full_coef[0]:.4g} * {f1} + ({full_coef[1]:.4g})",
                    "loso_mae": mae,
                    "loso_rmse": rmse,
                    "loso_r2": r2,
                }
            )

    # 2-4. Strictly positive features: power_1d, power_2d, ratio_2d
    if np.all(y > 0):
        pos_feats = [f for f in valid_feats if np.all(sub[f].values > 0)]
        if "power_1d" in fams:
            for f1 in pos_feats:
                lx = np.log(sub[f1].values.astype(float))
                ly = np.log(y)
                oof = np.zeros_like(y)
                for tr, te in logo.split(lx, ly, groups):
                    coef = np.polyfit(lx[tr], ly[tr], 1)
                    oof[te] = np.exp(coef[0] * lx[te] + coef[1])
                fc = np.polyfit(lx, ly, 1)
                mae, rmse, r2 = _eval_oof(oof)
                candidates.append(
                    {
                        "family": "power_1d",
                        "complexity": 3,
                        "features": (f1,),
                        "expression": f"{target_col} = {np.exp(fc[1]):.4g} * ({f1})^({fc[0]:.3f})",
                        "loso_mae": mae,
                        "loso_rmse": rmse,
                        "loso_r2": r2,
                    }
                )

        if "power_2d" in fams:
            for f1, f2 in combinations(pos_feats, 2):
                X_log = np.column_stack([np.ones(len(y)), np.log(sub[f1].values), np.log(sub[f2].values)])
                ly = np.log(y)
                oof = np.zeros_like(y)
                for tr, te in logo.split(X_log, ly, groups):
                    beta, *_ = np.linalg.lstsq(X_log[tr], ly[tr], rcond=None)
                    oof[te] = np.exp(X_log[te] @ beta)
                fb, *_ = np.linalg.lstsq(X_log, ly, rcond=None)
                mae, rmse, r2 = _eval_oof(oof)
                candidates.append(
                    {
                        "family": "power_2d",
                        "complexity": 5,
                        "features": (f1, f2),
                        "expression": f"{target_col} = {np.exp(fb[0]):.4g} * ({f1})^({fb[1]:.3f}) * ({f2})^({fb[2]:.3f})",
                        "loso_mae": mae,
                        "loso_rmse": rmse,
                        "loso_r2": r2,
                    }
                )

        if "ratio_2d" in fams:
            for f1, f2 in combinations(pos_feats, 2):
                for num_f, den_f in ((f1, f2), (f2, f1)):
                    xn = sub[num_f].values.astype(float)
                    xd = sub[den_f].values.astype(float)
                    oof = np.zeros_like(y)
                    for tr, te in logo.split(xn, y, groups):
                        a, c_off = _fit_ratio_profile(xn[tr], xd[tr], y[tr])
                        oof[te] = a * xn[te] / np.maximum(xd[te] + c_off, 1e-12)
                    fa, fc_off = _fit_ratio_profile(xn, xd, y)
                    mae, rmse, r2 = _eval_oof(oof)
                    candidates.append(
                        {
                            "family": "ratio_2d",
                            "complexity": 5,
                            "features": (num_f, den_f),
                            "expression": f"{target_col} = {fa:.4g} * {num_f} / ({den_f} + {fc_off:.4g})",
                            "loso_mae": mae,
                            "loso_rmse": rmse,
                            "loso_r2": r2,
                        }
                    )

    # 5. Two-feature linear: y = a * x1 + b * x2 + c (complexity 5)
    if "linear_2d" in fams:
        for f1, f2 in combinations(valid_feats, 2):
            X_lin = np.column_stack([np.ones(len(y)), sub[f1].values, sub[f2].values])
            oof = np.zeros_like(y)
            for tr, te in logo.split(X_lin, y, groups):
                beta, *_ = np.linalg.lstsq(X_lin[tr], y[tr], rcond=None)
                oof[te] = X_lin[te] @ beta
            fb, *_ = np.linalg.lstsq(X_lin, y, rcond=None)
            mae, rmse, r2 = _eval_oof(oof)
            candidates.append(
                {
                    "family": "linear_2d",
                    "complexity": 5,
                    "features": (f1, f2),
                    "expression": f"{target_col} = {fb[1]:.4g} * {f1} + {fb[2]:.4g} * {f2} + ({fb[0]:.4g})",
                    "loso_mae": mae,
                    "loso_rmse": rmse,
                    "loso_r2": r2,
                }
            )

    out = pd.DataFrame(candidates).sort_values(["loso_mae", "complexity"], ascending=[True, True]).reset_index(drop=True)
    return out.head(top_k)


def _predict_symbolic_candidate(
    df_tr: pd.DataFrame, df_te: pd.DataFrame, family: str, feats: tuple[str, ...], target_col: str
) -> np.ndarray:
    y_tr = df_tr[target_col].astype(float).values
    if family == "linear_1d":
        c = np.polyfit(df_tr[feats[0]].astype(float).values, y_tr, 1)
        return c[0] * df_te[feats[0]].astype(float).values + c[1]
    if family == "power_1d":
        c = np.polyfit(np.log(df_tr[feats[0]].astype(float).values), np.log(y_tr), 1)
        return np.exp(c[0] * np.log(df_te[feats[0]].astype(float).values) + c[1])
    if family == "power_2d":
        X_tr = np.column_stack([np.ones(len(y_tr)), np.log(df_tr[feats[0]].astype(float).values), np.log(df_tr[feats[1]].astype(float).values)])
        X_te = np.column_stack([np.ones(len(df_te)), np.log(df_te[feats[0]].astype(float).values), np.log(df_te[feats[1]].astype(float).values)])
        beta, *_ = np.linalg.lstsq(X_tr, np.log(y_tr), rcond=None)
        return np.exp(X_te @ beta)
    if family == "ratio_2d":
        a, c_off = _fit_ratio_profile(
            df_tr[feats[0]].astype(float).values, df_tr[feats[1]].astype(float).values, y_tr
        )
        return a * df_te[feats[0]].astype(float).values / np.maximum(df_te[feats[1]].astype(float).values + c_off, 1e-12)
    if family == "linear_2d":
        X_tr = np.column_stack([np.ones(len(y_tr)), df_tr[feats[0]].astype(float).values, df_tr[feats[1]].astype(float).values])
        X_te = np.column_stack([np.ones(len(df_te)), df_te[feats[0]].astype(float).values, df_te[feats[1]].astype(float).values])
        beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        return X_te @ beta
    raise ValueError(f"Unknown symbolic family: {family}")


def run_nested_lofo_symbolic_search(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str,
    allowed_families: set[str] | None = None,
) -> dict[str, Any]:
    """Unbiased nested Leave-One-Group-Out evaluation of symbolic formula selection."""
    sub = df.dropna(subset=[target_col, group_col]).copy().reset_index(drop=True)
    y = sub[target_col].astype(float).values
    groups = sub[group_col].astype(str).values
    logo = LeaveOneGroupOut()
    oof = np.zeros_like(y)
    selected_per_fold: list[dict[str, Any]] = []

    for tr, te in logo.split(sub, y, groups):
        df_tr = sub.iloc[tr].reset_index(drop=True)
        df_te = sub.iloc[te].reset_index(drop=True)
        inner_top = discover_symbolic_scaling_laws(
            df_tr, feature_cols, target_col, group_col, top_k=1, allowed_families=allowed_families
        ).iloc[0]
        fam = str(inner_top["family"])
        feats = tuple(inner_top["features"])
        oof[te] = _predict_symbolic_candidate(df_tr, df_te, fam, feats, target_col)
        selected_per_fold.append(
            {
                "held_out_group": str(groups[te[0]]),
                "selected_family": fam,
                "selected_features": list(feats),
                "inner_mae": round(float(inner_top["loso_mae"]), 4),
            }
        )

    return {
        "n_samples": len(sub),
        "n_groups": int(len(np.unique(groups))),
        "nested_mae": float(mean_absolute_error(y, oof)),
        "nested_rmse": float(root_mean_squared_error(y, oof)),
        "nested_r2": float(r2_score(y, oof)),
        "nested_spearman_r": float(spearmanr(y, oof).statistic),
        "selected_per_fold": selected_per_fold,
    }


def run_nested_lofo_named_ratios(
    df: pd.DataFrame,
    law_specs: list[tuple[str, str, str]],
    target_col: str,
    group_col: str,
) -> dict[str, Any]:
    """Unbiased nested Leave-One-Group-Out restricted strictly to an explicit list of named (name, num, den) ratio laws."""
    sub = df.dropna(subset=[target_col, group_col]).copy().reset_index(drop=True)
    y = sub[target_col].astype(float).values
    groups = sub[group_col].astype(str).values
    logo = LeaveOneGroupOut()
    oof = np.zeros_like(y)
    selected_per_fold: list[dict[str, Any]] = []

    for tr, te in logo.split(sub, y, groups):
        df_tr = sub.iloc[tr].reset_index(drop=True)
        df_te = sub.iloc[te].reset_index(drop=True)
        best_law = None
        best_mae = float("inf")
        for lname, num_c, den_c in law_specs:
            inner = fit_eval_ratio_law_oof(df_tr, num_c, den_c, target_col, group_col)
            if inner["mae"] < best_mae:
                best_mae = inner["mae"]
                best_law = (lname, num_c, den_c)
        assert best_law is not None
        lname, num_c, den_c = best_law
        a, c_off = _fit_ratio_profile(
            df_tr[num_c].astype(float).values, df_tr[den_c].astype(float).values, df_tr[target_col].astype(float).values
        )
        oof[te] = a * df_te[num_c].astype(float).values / np.maximum(df_te[den_c].astype(float).values + c_off, 1e-12)
        selected_per_fold.append(
            {"held_out_group": str(groups[te[0]]), "selected_law": lname, "inner_mae": round(best_mae, 4)}
        )

    return {
        "n_samples": len(sub),
        "n_groups": int(len(np.unique(groups))),
        "nested_mae": float(mean_absolute_error(y, oof)),
        "nested_rmse": float(root_mean_squared_error(y, oof)),
        "nested_r2": float(r2_score(y, oof)),
        "nested_spearman_r": float(spearmanr(y, oof).statistic),
        "selected_per_fold": selected_per_fold,
    }


def fit_eval_ratio_law_oof(
    df: pd.DataFrame,
    num_col: str,
    den_col: str,
    target_col: str,
    group_col: str,
) -> dict[str, Any]:
    """Fit y = a * x_num / (x_den + c) (c >= 0) via exact 1D profile optimization inside LeaveOneGroupOut."""
    sub = df.dropna(subset=[num_col, den_col, target_col, group_col]).copy().reset_index(drop=True)
    xn = sub[num_col].astype(float).values
    xd = sub[den_col].astype(float).values
    y = sub[target_col].astype(float).values
    groups = sub[group_col].astype(str).values
    logo = LeaveOneGroupOut()

    oof = np.zeros_like(y)
    fold_params: list[dict[str, Any]] = []
    for tr, te in logo.split(xn, y, groups):
        a, c_off = _fit_ratio_profile(xn[tr], xd[tr], y[tr])
        oof[te] = a * xn[te] / np.maximum(xd[te] + c_off, 1e-12)
        fold_params.append({"held_out_group": str(groups[te[0]]), "a": a, "c": c_off})

    fa, fc = _fit_ratio_profile(xn, xd, y)
    sub["y_pred_oof"] = oof
    sub["abs_err"] = np.abs(y - oof)
    return {
        "expression": f"{target_col} = {fa:.4g} * {num_col} / ({den_col} + {fc:.4g})",
        "full_a": fa,
        "full_c": fc,
        "fold_a_mean": float(np.mean([p["a"] for p in fold_params])),
        "fold_a_std": float(np.std([p["a"] for p in fold_params])),
        "fold_c_mean": float(np.mean([p["c"] for p in fold_params])),
        "fold_c_std": float(np.std([p["c"] for p in fold_params])),
        "mae": float(mean_absolute_error(y, oof)),
        "rmse": float(root_mean_squared_error(y, oof)),
        "r2": float(r2_score(y, oof)),
        "spearman_r": float(spearmanr(y, oof).statistic),
        "oof_df": sub,
        "fold_params": fold_params,
    }
