#!/usr/bin/env python3
"""Generate and cryptographically SHA-256 freeze prospective blind DMA predictions (v2.10).

Key pre-registration safeguards:
- Lazy-imports matplotlib ONLY inside plotting so `--verify` works in strict read-only / no-tmp sandboxes.
- Uses bounded 1D profile optimizer (_fit_ratio_profile) rather than Nelder-Mead.
- Selects 100% BCC-soluble Ti78-xNb22Mox (BLD_001) & Ti78-xNb22Fex (BLD_002) on an identical host,
  elevated-Ms Ti42Zr8Ni50-xFex (BLD_003), and near-RT Heusler Ni55-xCuxFe18Ga27 (BLD_004).
- Enforces strict whole-interval falsifiability (x_5 > kappa * Ms + 3.058 + 0.30) with explicit +/-0.30 at.%
  EDS composition tolerance margin, unified frozen JSON precision (6-decimal kappa, 3-decimal Q90=3.058 & RMSE=2.214)
  across nominal checks, Stage-0 gating, Markdown tables, and unblinded scoring, mutually exclusive verdict
  hierarchy, and deterministic per-series maximum pre-registered x6 shift ceilings.
- Auto-generates docs/BLIND_DMA_PROTOCOL.md directly from the frozen JSON (zero drift).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from strainglassdb.featurize import featurize_composition, featurize_host_dopant
from strainglassdb.loso import _fit_ratio_profile
from strainglassdb.schema import formula_to_atomic_fractions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RES_DIR = PROJECT_ROOT / "results"
FIG_DIR = RES_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

PRED_JSON = RES_DIR / "blind_dma_predictions.json"
SEAL_FILE = RES_DIR / "blind_dma_predictions.sha256"
PROTOCOL_MD = DOCS_DIR / "BLIND_DMA_PROTOCOL.md"

FAMILY_COLORS = {
    "Ti-Ni-X": "#0072B2",
    "Ti-Pd-X": "#D55E00",
    "Heusler-NiMnX": "#009E73",
    "Heusler-NiFeGa": "#CC79A7",
    "Fe-Pd": "#E69F00",
    "Other-Metallic": "#56B4E9",
    "Beta-Ti": "#6A3D9A",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _fit_ratio_law_ensemble(df: pd.DataFrame, num_col: str, den_col: str) -> dict[str, Any]:
    xn = df[num_col].astype(float).values
    xd = df[den_col].astype(float).values
    y = df["xc_at_pct"].astype(float).values
    groups = df["alloy_family"].astype(str).values

    full_a, full_c = _fit_ratio_profile(xn, xd, y)
    oof = np.zeros_like(y)
    fold_params: list[tuple[float, float]] = []
    for tr, te in LeaveOneGroupOut().split(xn, y, groups):
        fa, fc = _fit_ratio_profile(xn[tr], xd[tr], y[tr])
        fold_params.append((fa, fc))
        oof[te] = fa * xn[te] / np.maximum(xd[te] + fc, 1e-12)

    abs_res = np.abs(y - oof)
    return {
        "num_col": num_col,
        "den_col": den_col,
        "full_a": full_a,
        "full_c": full_c,
        "fold_params": fold_params,
        "oof_preds": oof,
        "lofo_mae": float(np.mean(abs_res)),
        "lofo_rmse": float(np.sqrt(np.mean((y - oof) ** 2))),
        "lofo_q90_abs_err": float(np.quantile(abs_res, 0.90)),
    }


def _make_ingot_formula(host_formula: str, dopant: str, replaced: str, x_atpct: float) -> str:
    fr = formula_to_atomic_fractions(host_formula)
    comp = {el: round(val * 100.0, 4) for el, val in fr.items()}
    if x_atpct > 0.0:
        if replaced not in comp or comp[replaced] <= x_atpct:
            raise ValueError(f"Cannot substitute {x_atpct} at.% {dopant} for {replaced} in {host_formula}")
        comp[replaced] = round(comp[replaced] - x_atpct, 4)
        comp[dopant] = round(comp.get(dopant, 0.0) + x_atpct, 4)

    def _fmt(v: float) -> str:
        return f"{int(round(v))}" if abs(v - round(v)) < 1e-6 else f"{v:.2f}".rstrip("0").rstrip(".")

    ordered = list(fr.keys()) + ([dopant] if dopant not in fr else [])
    formula = "".join(f"{el}{_fmt(comp[el])}" for el in ordered if comp.get(el, 0.0) > 0)
    formula_to_atomic_fractions(formula)
    return formula


def _build_blind_portfolio_v2() -> list[dict[str, Any]]:
    return [
        {
            "blind_id": "BLD_001",
            "series_name": "Ti78-xNb22Mox",
            "alloy_family": "Beta-Ti",
            "alloy_system": "Ti-Nb-Mo",
            "extrapolation_type": "unseen_alloy_family_continuous_bcc",
            "scientific_role": "Zero-shot prospective LOFO test on unseen Beta-Ti family with 100% continuous BCC solid solubility (eliminating intermetallic precipitation risk).",
            "host_formula": "Ti78Nb22",
            "dopant_species": "Mo",
            "replaced_species": "Ti",
            "parent_structure": "BCC_beta",
            "host_Ms_nominal_K": 340.0,
            "host_Ms_nominal_basis": "Standard zero-stress Ti-(100-y)Nby alpha'' Ms trend (~335–345 K); re-anchored via measured x=0 ingot DSC Ms_host_exp.",
            "recommended_heat_treatment": "Vacuum arc-melt (5x remelt under Ti-gettered Ar) -> homogenize 1273 K / 6 h in Ta-wrapped quartz ampoule -> ice-WQ (keep uniform CR/time-to-test across all 6 ingots).",
            "solubility_watch": "Continuous BCC solid solution across x=0..15 at.% Mo (preregistered max shifted x6=15.0 at.%); Stage-0 host check required (verify Ms_host_exp, Af<=440 K, O<0.2 at.%, athermal omega via XRD/TEM).",
            "max_preregistered_x6_at_pct": 15.0,
            "ingot_x_grid": [0.0, 1.5, 3.5, 5.5, 8.5, 11.0],
        },
        {
            "blind_id": "BLD_002",
            "series_name": "Ti78-xNb22Fex",
            "alloy_family": "Beta-Ti",
            "alloy_system": "Ti-Nb-Fe",
            "extrapolation_type": "unseen_alloy_family_high_potency",
            "scientific_role": "Zero-shot prospective LOFO test on unseen Beta-Ti family with larger atomic-size & modulus misfit (Fe vs Mo contrast on identical Ti78Nb22 host).",
            "host_formula": "Ti78Nb22",
            "dopant_species": "Fe",
            "replaced_species": "Ti",
            "parent_structure": "BCC_beta",
            "host_Ms_nominal_K": 340.0,
            "host_Ms_nominal_basis": "Identical Ti78Nb22 host to BLD_001 (enabling paired same-host Mo vs Fe potency contrast); re-anchored to measured x=0 DSC Ms_host_exp.",
            "recommended_heat_treatment": "Vacuum arc-melt (5x remelt under Ti-gettered Ar) -> homogenize 1273 K / 6 h in Ta-wrapped quartz ampoule -> ice-WQ (identical schedule to BLD_001).",
            "solubility_watch": "Complete BCC solubility at 1273 K across x=0..12 at.% Fe (preregistered max shifted x6=12.0 at.%); Stage-0 host check shared with BLD_001; fix quench-to-DMA wait time (<24 h) to prevent RT omega aging.",
            "max_preregistered_x6_at_pct": 12.0,
            "ingot_x_grid": [0.0, 1.0, 2.5, 4.0, 7.0, 9.5],
        },
        {
            "blind_id": "BLD_003",
            "series_name": "Ti42Zr8Ni50-xFex",
            "alloy_family": "Ti-Ni-X",
            "alloy_system": "Ti-Zr-Ni-Fe",
            "extrapolation_type": "elevated_Ms_non_precious_b2",
            "scientific_role": "Tests elevated-Ms (~375 K) B2 scaling without precious Pd/Pt/Au while keeping Af (~415 K) safely below the 450 K DMA ceiling.",
            "host_formula": "Ti42Zr8Ni50",
            "dopant_species": "Fe",
            "replaced_species": "Ni",
            "parent_structure": "B2",
            "host_Ms_nominal_K": 375.0,
            "host_Ms_nominal_basis": "Interpolated B2->B19' Ti(50-z)ZrzNi50 host trend (z=8 at.% Zr -> Ms~370–380 K, Af~410–420 K < 450 K DMA max).",
            "recommended_heat_treatment": "Vacuum arc-melt (4x remelt) -> homogenize 1273 K / 24 h -> solution-treat 1273 K / 1 h -> ice-WQ.",
            "solubility_watch": "Verify matrix Fe/Zr composition by EDS and confirm <5 vol.% (Ti,Zr)2Ni secondary phase via SEM/XRD across x=0..14 at.% Fe (hard preregistered ceiling x6<=14.0 at.%; deterministic No-Go if shift exceeds 14.0).",
            "max_preregistered_x6_at_pct": 14.0,
            "ingot_x_grid": [0.0, 2.5, 5.0, 7.5, 11.0, 14.0],
        },
        {
            "blind_id": "BLD_004",
            "series_name": "Ni55-xCuxFe18Ga27",
            "alloy_family": "Heusler-NiFeGa",
            "alloy_system": "Ni-Cu-Fe-Ga",
            "extrapolation_type": "underrepresented_heusler_near_rt",
            "scientific_role": "Extends sparse ferromagnetic Heusler-NiFeGa family (only 2 curated series) with near-RT T0 (~230–300 K).",
            "host_formula": "Ni55Fe18Ga27",
            "dopant_species": "Cu",
            "replaced_species": "Ni",
            "parent_structure": "L21",
            "host_Ms_nominal_K": 285.0,
            "host_Ms_nominal_basis": "Curated SRC_0137 / XC_025 host Ni55Fe18Ga27 Ms=284.9 K (slow-cooled reference; MUST re-anchor to ice-WQ x=0 ingot Ms_host_exp).",
            "recommended_heat_treatment": "Vacuum arc-melt (4x remelt) -> anneal 1273 K / 24 h -> ice-WQ across all 6 ingots (rapid quench suppresses fcc gamma phase).",
            "solubility_watch": "Verify single-phase L21/B2 matrix (<5 vol.% fcc gamma phase) and check L21 ordering reflections by XRD/SEM across x=0..14 at.% Cu (hard preregistered ceiling x6<=14.0 at.%; deterministic No-Go if shift exceeds 14.0).",
            "max_preregistered_x6_at_pct": 14.0,
            "ingot_x_grid": [0.0, 2.5, 5.0, 7.5, 11.0, 14.0],
        },
    ]


def _plot_blind_preregistration_v2(
    df_pd: pd.DataFrame, laws: dict[str, Any], targets: list[dict[str, Any]], q90_band: float, out_path: Path
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Panel (a): Consistent single-law curve (Eshelby_Homologous_Size) + stars at exact same law prediction
    l_sz = laws["Eshelby_Homologous_Size"]
    a_sz, c_sz = l_sz["full_a"], l_sz["full_c"]
    df_plot = df_pd.copy()
    df_plot["scale_x"] = df_plot["host_Ms_over_Tm"] / (df_plot["eshelby_r_GPa"] + c_sz)

    for fam in sorted(df_plot["alloy_family"].unique()):
        sf = df_plot[df_plot["alloy_family"] == fam]
        ax1.scatter(
            sf["scale_x"],
            sf["xc_at_pct"],
            color=FAMILY_COLORS.get(fam, "#555555"),
            s=48,
            alpha=0.68,
            edgecolor="white",
            linewidth=0.5,
            label=f"Curated: {fam}",
            zorder=3,
        )

    xx = np.linspace(0, max(df_plot["scale_x"].max(), 0.068) * 1.04, 100)
    ax1.plot(xx, a_sz * xx, "k--", lw=1.5, alpha=0.82, label="Size-only Eshelby Law")
    ax1.fill_between(
        xx,
        np.maximum(0, a_sz * xx - l_sz["lofo_rmse"]),
        a_sz * xx + l_sz["lofo_rmse"],
        color="#888888",
        alpha=0.14,
        label=f"±1 LOFO RMSE ({l_sz['lofo_rmse']:.2f} at.%)",
    )

    label_positions = {
        "BLD_001": (0.036, 1.0),
        "BLD_002": (0.0012, 10.6),
        "BLD_003": (0.015, 12.6),
        "BLD_004": (0.044, 4.7),
    }
    arrow_styles = {
        "BLD_001": dict(arrowstyle="->", color="#B22222", lw=0.85, shrinkA=2, shrinkB=6, connectionstyle="arc3,rad=0.22"),
        "BLD_002": dict(arrowstyle="->", color="#B22222", lw=0.85, shrinkA=2, shrinkB=6, connectionstyle="arc3,rad=0.46"),
        "BLD_003": dict(arrowstyle="->", color="#B22222", lw=0.85, shrinkA=2, shrinkB=6),
        "BLD_004": dict(arrowstyle="->", color="#B22222", lw=0.85, shrinkA=2, shrinkB=6),
    }
    sz_q90 = l_sz["lofo_q90_abs_err"]
    for idx_t, t in enumerate(targets):
        sx = t["descriptors"]["host_Ms_over_Tm"] / (t["descriptors"]["eshelby_r_GPa"] + c_sz)
        # Plot star AND error bar using the EXACT same Size-only law (zero curve/error-bar mismatch!)
        y_sz = t["xc_prediction"]["individual_laws_at_pct"]["Eshelby_Homologous_Size"]
        y_ens = t["xc_prediction"]["ensemble_mean_at_pct"]
        ax1.errorbar(
            sx,
            y_sz,
            yerr=sz_q90,
            fmt="*",
            ms=13,
            color="#D55E00",
            ecolor="#D55E00",
            elinewidth=1.35,
            capsize=3.5,
            markeredgecolor="black",
            markeredgewidth=0.7,
            label=f"Blind target (±Size Q90={sz_q90:.2f})" if idx_t == 0 else None,
            zorder=6,
        )
        ax1.annotate(
            f"{t['blind_id']}: {t['series_name']}\n(Size={y_sz:.1f}, Ens={y_ens:.1f})",
            xy=(sx, y_sz),
            xytext=label_positions[t["blind_id"]],
            textcoords="data",
            fontsize=7.3,
            fontweight="bold",
            color="#B22222",
            ha="left",
            va="center",
            arrowprops=arrow_styles[t["blind_id"]],
            zorder=7,
        )

    ax1.set_xlim(0, 0.072)
    ax1.set_ylim(-0.6, 19.6)
    ax1.set_xlabel("Size-Only Eshelby Coordinate $(M_s^{\\mathrm{host}}/T_m)/(G_{\\mathrm{host}}\\delta r + c)$ (GPa$^{-1}$)")
    ax1.set_ylabel("Critical Concentration $x_c$ (at.%)")
    ax1.set_title("(a) Blind v2.10 Targets on Size-Only Eshelby Curve (Track 1)")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper left", fontsize=6.9, ncol=2)

    # Panel (b): 6-Ingot Falsifiable Bracketing Ladder with calibrated empirical Q90 band
    y_pos = np.arange(len(targets))[::-1]
    state_colors = {
        "Host_MT": "#4D4D4D",
        "MT": "#0072B2",
        "MT_or_Crossover": "#56B4E9",
        "Boundary_Crossover_or_STG": "#E69F00",
        "STG": "#009E73",
        "STG_Falsification_Probe": "#005A32",
    }
    used_labels: set[str] = set()
    for yi, t in zip(y_pos, targets):
        xc_m = t["xc_prediction"]["ensemble_mean_at_pct"]
        xc_lo = t["xc_prediction"]["empirical_q90_low_at_pct"]
        xc_hi = t["xc_prediction"]["empirical_q90_high_at_pct"]
        ax2.barh(yi, xc_hi - xc_lo, left=xc_lo, height=0.36, color="#D55E00", alpha=0.18, edgecolor="#D55E00", lw=1.0, zorder=2)
        ax2.plot([xc_m, xc_m], [yi - 0.18, yi + 0.18], color="#D55E00", lw=2.3, zorder=3)
        for ing in t["ingot_matrix"]:
            st = ing["predicted_phase_class"]
            lbl = st.replace("_", " ") if st not in used_labels else None
            used_labels.add(st)
            ax2.scatter(
                ing["x_at_pct"],
                yi,
                s=64,
                color=state_colors.get(st, "#333333"),
                edgecolor="white",
                linewidth=0.8,
                zorder=5,
                label=lbl,
            )
            ax2.annotate(
                f"{ing['x_at_pct']:g}",
                (ing["x_at_pct"], yi),
                textcoords="offset points",
                xytext=(0, 14),
                ha="center",
                fontsize=7.6,
                color="#222222",
            )
        ax2.text(
            14.5,
            yi,
            f"$\\hat{{x}}_c={xc_m:.1f}$\n(top int. \u2265{t['falsifiability_check']['top_interval_lower_at_pct']:g})",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color="#B22222",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{t['blind_id']}\n{t['series_name']}\n({t['alloy_family']})" for t in targets], fontsize=8.2)
    ax2.set_xlim(-0.8, 19.2)
    ax2.set_ylim(-0.65, len(targets) - 0.25)
    ax2.set_xlabel("Dopant $x$ (at.%)  [Orange bar = 3-law ens. $\\hat{x}_c$ & empirical Q90 band]")
    ax2.set_title("(b) Whole-Interval Falsifiable 6-Ingot Matrix (24 Ingots)")
    ax2.grid(axis="x", alpha=0.22)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.19),
        ncol=3,
        fontsize=7.2,
        frameon=True,
        title="Predicted Ingot State (Dark Green = Whole-Interval Falsification Probe)",
        title_fontsize=7.5,
    )

    fig.suptitle("Pre-Registered Prospective Blind DMA Portfolio v2.10 (Cryogenic LN2 DMA: 100–450 K, 0.2–20 Hz)", fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _write_protocol_from_frozen(payload: dict[str, Any], sha256_hex: str) -> None:
    """Auto-generate docs/BLIND_DMA_PROTOCOL.md strictly from frozen JSON so zero drift can occur."""
    cal = payload["ensemble_lofo_calibration_track1_N27"]
    crit = payload["preregistered_evaluation_criteria"]
    rows_md = []
    for t in payload["blind_series"]:
        p = t["xc_prediction"]
        t0 = t["T0_expectation"]
        grid_str = ", ".join(f"{ing['x_at_pct']:g}" for ing in t["ingot_matrix"])
        rows_md.append(
            f"| **`{t['blind_id']}`** | `{t['series_name']}` | `{t['alloy_family']}` | {t['host_Ms_nominal_K']:.0f} K | "
            f"**{p['ensemble_mean_at_pct']:.2f}** (disp. ±{p['model_fold_dispersion_sd_at_pct']:.2f}) | "
            f"`[{p['empirical_q90_low_at_pct']:.2f}, {p['empirical_q90_high_at_pct']:.2f}]` | "
            f"`{p['conditional_Ms_sensitivity_at_pct_per_K']:.6f}` | `{t0['expected_T0_window_K'][0]:.0f}–{t0['expected_T0_window_K'][1]:.0f} K` | "
            f"`{grid_str}` (top int. `[{t['falsifiability_check']['top_interval_lower_at_pct']:g},{t['falsifiability_check']['x_max_at_pct']:g}]` > `{p['empirical_q90_high_at_pct']:.2f}`) |"
        )
    table_md = "\n".join(rows_md)

    md = f"""# StrainGlassDB — Pre-Registered Prospective Blind DMA Validation Protocol (v2.10)

> **Status**: Cryptographically frozen BEFORE alloy synthesis and testing (`{payload['preregistration_utc']}`)  
> **Frozen Predictions**: `results/blind_dma_predictions.json`  
> **SHA-256 Seal**: `{sha256_hex}` (`results/blind_dma_predictions.sha256`)  
> **Authoritative Executable Scorer**: `src/strainglassdb/blind_scoring.py` (`evaluate_stage0_gate` & `score_blind_series`, checksum-sealed in frozen JSON)  
> **Verification Command**: `.venv/bin/python scripts/07_freeze_blind_predictions.py --verify` (read-only safe, zero Matplotlib dependency)

---

## 1. Scientific Purpose & Pre-Registration Safeguards (v2.10)

1. **Continuous Solid-Solution Design**: Pairs 100% continuous BCC-soluble **`Ti78-xNb22Mox`** (`BLD_001`) with **`Ti78-xNb22Fex`** (`BLD_002`) on an identical `Ti78Nb22` host ingot to test a **zero-shot unseen alloy family (`Beta-Ti`, 0 series in `systems_xc.csv`)** while isolating the Mo vs Fe Eshelby size/potency contrast; complements them with elevated-$M_s$ non-precious **`Ti42Zr8Ni50-xFex`** (`BLD_003`) and sparse ferromagnetic Heusler **`Ni55-xCuxFe18Ga27`** (`BLD_004`).
2. **Mandatory Stage-0 Host Go/No-Go & Strict Composition-Margin Gate**: Before melting doped ingots, each `x = 0` host (`Ti78Nb22`, `Ti42Zr8Ni50`, `Ni55Fe18Ga27`) MUST pass DSC + RT XRD + EDS confirmation: (i) measurable first-order $M_s^{{\\text{{host,exp}}}}$, (ii) complete reverse reset $A_f^{{\\text{{host,exp}}}} \\le 440\\text{{ K}}$ inside the 450 K DMA ceiling, (iii) verified single-phase matrix (secondary phase $< 5\\text{{ vol.\\%}}$, plus O $< 0.2\\text{{ at.\\%}}$ and fixed $< 24\\text{{ h}}$ quench-to-DMA wait time for `Ti78Nb22` $\\omega$ control), and (iv) **strict pre-melting conditional falsifiability inequality with explicit $\\pm 0.30\\text{{ at.\\%}}$ EDS tolerance margin**:
   $$x_5 > \\kappa M_s^{{\\text{{host,exp}}}} + Q_{{90}} + 0.30$$
   evaluated **strictly using the identical 6-decimal `conditional_Ms_sensitivity_at_pct_per_K` ($\\kappa$, displayed verbatim to 6 decimals in Section 2) and 3-decimal `falsification_tol_at_pct` ($Q_{{90}} = {crit['falsification_tol_at_pct']:.3f}\\text{{ at.\\%}}$)** across nominal checks, Stage-0 gating, and final unblinded scoring. Using the strict inequality (`>`) guarantees that even at the exact worst-case permissible $-0.30\\text{{ at.\\%}}$ EDS deviation, $x_{{5,\\text{{meas}}}} \\ge x_5 - 0.30 > U$ remains strictly outside the Q90 band. If upward host-$M_s$ drift causes $x_5 \\le U + 0.30$ (where $U = \\kappa M_s^{{\\text{{host,exp}}}} + {crit['falsification_tol_at_pct']:.3f}$), deterministically shift $[x_5, x_6]$ prior to melting to $[x_5^{{\\text{{new}}}}, x_6^{{\\text{{new}}}}] = [\\lceil(U + 0.50)\\rceil_{{0.5}},\\ \\lceil(U + 0.50)\\rceil_{{0.5}} + 3.0]$ **if and only if** $x_6^{{\\text{{new}}}} \\le x_{{6,\\max}}^{{\\text{{sol}}}}$ (hard per-series pre-registered ceilings stored in JSON: `BLD_001: 15.0`, `BLD_002: 12.0`, `BLD_003: 14.0`, `BLD_004: 14.0 at.%`). If $x_6^{{\\text{{new}}}} > x_{{6,\\max}}^{{\\text{{sol}}}}$, the series is **deterministically flagged `Host_Stage0_GridInsufficient`** prior to melting doped ingots (zero researcher degrees of freedom). Any host failing (i)–(iii) is flagged `Host_Stage0_OutOfDomain`.
3. **Whole-Interval Falsifiability Guaranteed on Every Series**: Every 6-ingot baseline grid (**4 series × 6 baseline ingots = 24 baseline ingots**, or **23 distinct arc-melted ingots** sharing the `Ti78Nb22` host; plus at most **1 pre-registered conditional bisecting ingot** at $x_1/2$ per series, up to 4 across the portfolio, only if left-censoring occurs without low-side falsification) satisfies $x_5 > \\kappa M_s^{{\\text{{host,nom}}}} + {crit['falsification_tol_at_pct']:.3f} + 0.30$, guaranteeing unambiguous high-side **Bracketed Falsification** and **Right-Censored Falsification**. (`BLD_001`, `BLD_003`, and `BLD_004` are also low-side whole-interval falsifiable; for `BLD_002`, because $\\hat{{x}}_c - Q_{{90}} \\approx 0.27\\text{{ at.\\%}}$ approaches zero, left-censoring at $x_1=1.0$ triggers the single pre-registered $0.5\\text{{ at.\\%}}$ bisecting ingot while high-side and right-censoring remain strictly falsifiable.)
4. **Strictly Nested Outer-Fold Empirical Calibration**: On Track-1 ($N=27$), the 3-law ensemble LOFO OOF achieves MAE = **`{cal['ensemble_oof_mae_at_pct']:.3f}` at.%**, RMSE = **`{cal['ensemble_oof_rmse_at_pct']:.3f}` at.%**, empirical Q90 = **`{cal['ensemble_oof_q90_abs_err_at_pct']:.3f}` at.%**, with **strictly nested outer-fold coverage = `{cal['strict_nested_outer_coverage_count']}/{cal['n_series']}` ({100.0*cal['strict_nested_outer_coverage_rate']:.1f}%)** (inner LOFO Q90 re-fit strictly inside each outer training set with zero outer-family leakage). For the unseen `Beta-Ti` family, this band is labeled an **empirical cross-family error band** (and `T0` prior windows draw on the 9 curated `Beta-Ti` samples in `samples.csv`, whereas `x_c` training uses 0 `Beta-Ti` series).
5. **Auto-synced from frozen JSON**: Every number in Section 2 below is generated directly from `results/blind_dma_predictions.json`.

---

## 2. Frozen Blind Portfolio v2.10 (4 Series, 24 Baseline Ingots / 23 Distinct Melts)

| Blind ID | Series | Family | Nominal $M_s^{{\\text{{host}}}}$ | Ensemble $\\hat{{x}}_c$ (at.%) | Empirical Q90 Band | $\\kappa$ (at.%/K) | Expected $T_0$ Window | 6-Ingot Baseline Grid ($x$, at.%) & Top Falsifiable Interval |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
{table_md}

> **Priority Minimal 2-Series Lab Pair**: **`BLD_001` (`Ti78-xNb22Mox`) + `BLD_002` (`Ti78-xNb22Fex`)** (11 distinct arc-melted ingots sharing `Ti78Nb22`) — tests a completely unseen alloy family (`Beta-Ti`, 0 series in `systems_xc.csv`) AND isolates the Mo vs Fe Eshelby size/potency ratio on an identical `Ti78Nb22` host ingot.

---

## 3. Experimental Synthesis, Blind Coding & DMA SOP

1. **Random Blind Sample IDs**: Before DSC/DMA testing, assign randomized blind specimen IDs so the operator fitting $T_g(\\omega)$ and $T_0$ is blinded to nominal $x$ and predicted phase state.
2. **Arc Melting & Heat Treatment**:
   - Arc-melt $\\ge 99.95\\text{{ wt.\\%}}$ charges under Ti-gettered Ar (4–5 remelts, mass loss $< 0.3\\text{{ wt.\\%}}$); wrap `Beta-Ti` and `Ti-Zr-Ni` ingots in Ta foil inside Ar-backfilled quartz ampoules.
   - `BLD_001` & `BLD_002` (`Beta-Ti`): Homogenize 1273 K / 6 h -> ice-WQ; fix quench-to-DMA elapsed time ($< 24\\text{{ h}}$) and keep cold-rolling/oxygen protocol identical across all ingots.
   - `BLD_003` (`Ti-Zr-Ni-Fe`): Homogenize 1273 K / 24 h -> ST 1273 K / 1 h -> ice-WQ.
   - `BLD_004` (`Ni-Cu-Fe-Ga`): Anneal 1273 K / 24 h -> ice-WQ across all 6 ingots (must re-anchor to ice-WQ `x=0` host $M_s^{{\\text{{host,exp}}}}$).
3. **Mandatory Phase-Purity & Measured-Composition Gate**:
   - **RT XRD** (allowing expected thermal martensite at low $x$) + **SEM/EDS** on every ingot: confirm matrix composition within $\\pm 0.30\\text{{ at.\\%}}$ of nominal and secondary precipitate fraction $< 5\\text{{ vol.\\%}}$. All unblinded interval evaluations strictly use the **EDS-measured matrix dopant concentration $x_{{i,\\text{{meas}}}}$** for every qualified single-phase ingot (recording any $> 0.30\\text{{ at.\\%}}$ drift explicitly). Ingots with secondary phase $\\ge 5\\text{{ vol.\\%}}$ or severe matrix depletion are classified **Out-of-Domain (Track-2)** prior to unblinding.
4. **DSC & Cryogenic LN$_2$ DMA**:
   - **DSC**: Cooling/heating at 10 K/min from `450 K` down to `120 K` (extract $M_s, M_f, A_s, A_f, \\Delta H$).
   - **DMA**: Single-cantilever/3-point bending, cooling sweep **`450 K -> 100 K`** at **2 K/min** across 7 frequencies **`0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0 Hz`**; repeat one check scan to verify reproducibility.
   - **Vogel–Fulcher Confirmation (Locked Residual Domain)**: Fit storage-modulus dip $T_g(\\omega)$ to $\\omega = \\omega_0 \\exp[-E_a / (k_B (T_g - T_0))]$ vs. linear Arrhenius ($T_0 \\equiv 0$) on the **same $\\ln\\omega$ residual domain** across all 7 measured frequencies ($n = 7$); require $E_a > 0$, $R^2_{{\\ln\\omega}} \\ge 0.98$, strictly lower $\\text{{RMSE}}_{{\\ln\\omega}}$ and strictly lower $\\text{{AIC}} = n\\ln(\\text{{RSS}}/n) + 2k$ ($k_{{\\text{{VF}}}}=3$ vs. $k_{{\\text{{Arr}}}}=2$) than Arrhenius, $\\Delta T_g(0.2 \\to 20\\text{{ Hz}}) \\ge 3.0\\text{{ K}}$, $1 < T_g(1\\text{{ Hz}}) - T_0 < 150\\text{{ K}}$, and DSC $\\Delta H < 1.5\\text{{ J/g}}$.

---

## 4. Pre-Registered Exhaustive & Mutually Exclusive Evaluation Criteria

All evaluations are executed verbatim by the checksum-sealed reference implementation **`src/strainglassdb/blind_scoring.py`** (`evaluate_stage0_gate` and `score_blind_series`) using the **zero-free-parameter conditional prediction** $\\hat{{x}}_c^{{\\text{{cond}}}} = \\kappa \\cdot M_s^{{\\text{{host,exp}}}}$ (frozen JSON 6-decimal $\\kappa$), **EDS-measured matrix compositions $x_{{i,\\text{{meas}}}}$**, and **3-decimal tolerances** ($\\text{{RMSE}} = {crit['strong_confirmation_tol_at_pct']:.3f}\\text{{ at.\\%}}$, $Q_{{90}} = {crit['falsification_tol_at_pct']:.3f}\\text{{ at.\\%}}$), while also reporting raw nominal error.

### 4.1 Qualified Doped-Ingot Domain & Three-State Classification
Let $S_{{\\text{{doped}}}} = \\{{(x_{{(1)}}, s_{{(1)}}), \\dots, (x_{{(m)}}, s_{{(m)}})\\}}$ be **all doped ingots ($x > 0$ ONLY; the `x = 0` host ingot is used exclusively for Stage-0 anchoring and is NEVER used as a primary crossing lower bound)** that pass the Section 3 single-phase & composition gate (secondary phase $< 5\\text{{ vol.\\%}}$, no severe matrix depletion) and complete both Section 3.4 scans — **DSC (`450 -> 120 K`) and DMA (`450 -> 100 K`)** — ordered strictly by increasing EDS-measured matrix dopant concentration $x_{{(1)}} < x_{{(2)}} < \\dots < x_{{(m)}}$. **No active-signal precondition is used to exclude flat scans**: every qualified doped ingot is exhaustively classified into exactly one of three states:
- **`VF_STG`**: Macroscopic first-order MT completely suppressed (DSC $\\Delta H < 1.5\\text{{ J/g}}$, no MT peak) AND all Section 3.4 Vogel–Fulcher criteria satisfied ($E_a > 0$, $R^2_{{\\ln\\omega}} \\ge 0.98$, VF strictly beats Arrhenius in $\\text{{RMSE}}_{{\\ln\\omega}}$ and AIC on the 7-point $\\ln\\omega$ domain, $\\Delta T_g \\ge 3.0\\text{{ K}}$, $1 < T_g(1\\text{{ Hz}}) - T_0 < 150\\text{{ K}}$).
- **`MacroMT`**: Detectable macroscopic first-order MT remains present (covering both pure `MT` and `Crossover` ingots that still exhibit a first-order MT peak/step, matching `x_mt_max_at_pct` in `systems_xc.csv`).
- **`Non_VF_NoMT`**: Macroscopic MT absent AND Section 3.4 VF-STG criteria not satisfied (covering a flat non-transforming parent phase, freezing below the `100 K` scan limit, or a non-VF dispersive anomaly).

**Strict Lowest-$x$ `VF_STG` Binding & Rule Precedence**: Rules 1 and 2 ALWAYS take strict precedence over Rules 3–6. Any primary crossing is bound strictly to the **lowest-$x$ (first) `VF_STG` ingot** at index $j^*$: if $j^* = 1$ (lowest doped ingot is `VF_STG`), the series enters Rule 2 exclusively regardless of any higher-$x$ MT re-entry or oscillation; if $j^* \\ge 2$, any higher-$x$ non-monotonic MT re-entry at indices $> j^*$ is ignored.

### 4.2 Complete Mutually Exclusive Decision Tree (`score_blind_series`)
Every series maps deterministically to **exactly one** final verdict in strict sequential order:

1. **Rule 1 (`Out_of_Domain` — Pre-Condition & Structural Validity)**: Triggered immediately — **before computing $\\hat{{x}}_c^{{\\text{{cond}}}}$** (`xc_cond = None`) — if (a) the `x = 0` host fails Stage-0 (`Host_Stage0_OutOfDomain` or `Host_Stage0_GridInsufficient`) or $M_s^{{\\text{{host,exp}}}}$ is missing/non-finite; OR (after verified host $M_s$) if (b) $m = 0$ (no qualified single-phase doped ingots), OR (c) two qualified doped ingots share an identical measured composition with conflicting states (or an invalid $x_{{\\text{{meas}}}} \\le 0$).
2. **Rule 2 (`Left_Censored_Branch` — Lowest Qualified Doped Ingot $s_{{(1)}} = \\text{{VF\\_STG}}$)**:
   - If $x_{{(1)}} < \\hat{{x}}_c^{{\\text{{cond}}}} - {crit['falsification_tol_at_pct']:.3f}$ -> **`Left_Censored_Falsification`** (unambiguous overprediction).
   - Otherwise, synthesize the single pre-registered conditional bisecting ingot at nominal $x_1 / 2$ (until that bisecting ingot is tested, `score_blind_series()` returns the explicit non-terminal intermediate status **`Awaiting_Bisection_Ingot`**):
     - If the bisecting ingot fails Section 3 single-phase purity, yields `Non_VF_NoMT`, or has invalid/inverted $x_{{1/2,\\text{{meas}}}} \\le 0$ or $x_{{1/2,\\text{{meas}}}} \\ge x_{{(1)}}$ -> **`Out_of_Domain`**.
     - If the bisecting ingot is `VF_STG` with $x_{{1/2,\\text{{meas}}}} < \\hat{{x}}_c^{{\\text{{cond}}}} - {crit['falsification_tol_at_pct']:.3f}$ -> **`Left_Censored_Falsification`**.
     - If the bisecting ingot is `VF_STG` with $x_{{1/2,\\text{{meas}}}} \\ge \\hat{{x}}_c^{{\\text{{cond}}}} - {crit['falsification_tol_at_pct']:.3f}$ -> terminal verdict **`Left_Censored_UnderResolved`** (no further ingots added, never counted as confirmation).
     - If the bisecting ingot is `MacroMT` with strictly ordered $0 < x_{{1/2,\\text{{meas}}}} < x_{{(1)}}$ -> forms the primary doped crossing bracket $[x_{{\\text{{lo}}}}, x_{{\\text{{hi}}}}] = [x_{{1/2,\\text{{meas}}}}, x_{{(1)}}]$ and proceeds to **Rules 3–5**.
3. **Rules 3–5 (Primary Crossing Bound to Lowest-$x$ `VF_STG` at Index $j^* \\ge 2$)**: If `VF_STG` exists in $S_{{\\text{{doped}}}}$ (with $s_{{(1)}} \\ne \\text{{VF\\_STG}}$), let $j^* \\ge 2$ be the smallest index with $s_{{(j^*)}} = \\text{{VF\\_STG}}$:
   - If the **immediately preceding** ingot $s_{{(j^*-1)}} = \\text{{Non\\_VF\\_NoMT}}$ -> **`Out_of_Domain`** (primary boundary blocked; non-adjacent `Non_VF_NoMT` at indices $< j^*-1$ does not block a valid adjacent `MacroMT` $\\to$ `VF_STG` bracket).
   - Otherwise ($s_{{(j^*-1)}} = \\text{{MacroMT}}$), set $[x_{{\\text{{lo}}}}, x_{{\\text{{hi}}}}] = [x_{{(j^*-1)}}, x_{{(j^*)}}]$:
     - **Rule 3 (`Strong_Confirmation`)**: $[x_{{\\text{{lo}}}}, x_{{\\text{{hi}}}}]$ overlaps $[\\hat{{x}}_c^{{\\text{{cond}}}} - {crit['strong_confirmation_tol_at_pct']:.3f},\\ \\hat{{x}}_c^{{\\text{{cond}}}} + {crit['strong_confirmation_tol_at_pct']:.3f}]$ at.% (1× ensemble LOFO RMSE).
     - **Rule 4 (`Consistent`)**: Does NOT meet Rule 3 AND overlaps $[\\hat{{x}}_c^{{\\text{{cond}}}} - {crit['falsification_tol_at_pct']:.3f},\\ \\hat{{x}}_c^{{\\text{{cond}}}} + {crit['falsification_tol_at_pct']:.3f}]$ at.% (calibrated ensemble LOFO Q90).
     - **Rule 5 (`Bracketed_Falsification`)**: Lies strictly outside $\\hat{{x}}_c^{{\\text{{cond}}}} \\pm {crit['falsification_tol_at_pct']:.3f}$ at.% ($x_{{\\text{{hi}}}} < \\hat{{x}}_c^{{\\text{{cond}}}} - {crit['falsification_tol_at_pct']:.3f}$ or $x_{{\\text{{lo}}}} > \\hat{{x}}_c^{{\\text{{cond}}}} + {crit['falsification_tol_at_pct']:.3f}$).
4. **Rule 6 (`Right_Censored_Falsification` vs. `Out_of_Domain` — Zero `VF_STG` Anywhere in $S_{{\\text{{doped}}}}$)**:
   - If ANY qualified doped ingot is `Non_VF_NoMT` -> **`Out_of_Domain`**.
   - Otherwise (every qualified doped ingot is `MacroMT`): if highest qualified $x_{{(m)}} > \\hat{{x}}_c^{{\\text{{cond}}}} + {crit['falsification_tol_at_pct']:.3f}$ -> **`Right_Censored_Falsification`**; else ($x_{{(m)}} \\le \\hat{{x}}_c^{{\\text{{cond}}}} + {crit['falsification_tol_at_pct']:.3f}$) -> **`Out_of_Domain`** (never counted as confirmation).
"""
    PROTOCOL_MD.write_text(md, encoding="utf-8")


def generate_and_freeze() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_x = pd.read_csv(PROC_DIR / "systems_xc_features.csv")
    df_s = pd.read_csv(PROC_DIR / "samples_features.csv")
    df_pd = df_x[df_x["defect_mechanism"] == "point_defect"].copy().reset_index(drop=True)

    laws = {
        "Eshelby_Homologous_Size": _fit_ratio_law_ensemble(df_pd, "host_Ms_over_Tm", "eshelby_r_GPa"),
        "Eshelby_Homologous_Potency": _fit_ratio_law_ensemble(df_pd, "host_Ms_over_Tm", "eshelby_potency_GPa"),
        "Eshelby_Ms_Potency": _fit_ratio_law_ensemble(df_pd, "parent_Ms_K", "eshelby_potency_GPa"),
    }

    # Exact 3-law ensemble LOFO OOF calibration & outer-fold coverage check
    y_pd = df_pd["xc_at_pct"].astype(float).values
    groups_pd = df_pd["alloy_family"].astype(str).values
    ens_oof = np.mean(np.vstack([laws[k]["oof_preds"] for k in laws]), axis=0)
    ens_abs = np.abs(y_pd - ens_oof)
    ens_mae = float(np.mean(ens_abs))
    ens_rmse = float(np.sqrt(np.mean((y_pd - ens_oof) ** 2)))
    ens_q90 = float(np.quantile(ens_abs, 0.90))

    # Strictly nested outer-fold empirical coverage (ZERO outer-family leakage!)
    # Inside each outer training fold (5 families), run an inner LOFO of the 3-law ensemble
    # to estimate Q90 strictly from training families, then test coverage on the unseen outer family.
    covered = 0
    for tr, te in LeaveOneGroupOut().split(df_pd, y_pd, groups_pd):
        df_tr = df_pd.iloc[tr].reset_index(drop=True)
        y_tr = df_tr["xc_at_pct"].astype(float).values
        inner_oofs = []
        for lname, (nc, dc) in [
            ("Eshelby_Homologous_Size", ("host_Ms_over_Tm", "eshelby_r_GPa")),
            ("Eshelby_Homologous_Potency", ("host_Ms_over_Tm", "eshelby_potency_GPa")),
            ("Eshelby_Ms_Potency", ("parent_Ms_K", "eshelby_potency_GPa")),
        ]:
            inner_res = _fit_ratio_law_ensemble(df_tr, nc, dc)
            inner_oofs.append(inner_res["oof_preds"])
        inner_ens_abs = np.abs(y_tr - np.mean(np.vstack(inner_oofs), axis=0))
        q90_tr = float(np.quantile(inner_ens_abs, 0.90))
        covered += int(np.sum(ens_abs[te] <= q90_tr))

    # T0 exploratory window reference (explicitly framed as prior range, not precision prediction)
    t0x = df_x.dropna(subset=["T0_at_xc_K"]).copy()
    t0_slope, t0_intercept = [float(v) for v in np.polyfit(t0x["host_chi_mean"], t0x["T0_at_xc_K"], 1)]
    t0_resid_sd = float(np.std(t0x["T0_at_xc_K"] - (t0_slope * t0x["host_chi_mean"] + t0_intercept)))
    t0_fam_stats = (
        df_s[(df_s["defect_mechanism"] == "point_defect") & df_s["T0_K"].notna()]
        .groupby("alloy_family")["T0_K"]
        .agg(["count", "mean", "std", "min", "max"])
        .to_dict(orient="index")
    )

    targets_out: list[dict[str, Any]] = []
    for spec in _build_blind_portfolio_v2():
        hd = featurize_host_dopant(spec["host_formula"], spec["dopant_species"], spec["replaced_species"])
        ms_nom = float(spec["host_Ms_nominal_K"])
        ms_tm = ms_nom / hd["host_Tm_mean_K"]
        er = hd["eshelby_r_GPa"]
        ep = hd["eshelby_potency_GPa"]

        law_preds: dict[str, float] = {}
        fold_all: list[float] = []
        for lname, info in laws.items():
            num_val = ms_tm if info["num_col"] == "host_Ms_over_Tm" else ms_nom
            den_val = er if info["den_col"] == "eshelby_r_GPa" else ep
            law_preds[lname] = float(info["full_a"] * num_val / (den_val + info["full_c"]))
            for fa, fc in info["fold_params"]:
                fold_all.append(float(fa * num_val / (den_val + fc)))

        ens_mean = float(np.mean(list(law_preds.values())))
        disp_sd = float(np.std(fold_all))
        kappa_per_K = ens_mean / ms_nom

        # Verify STRICT WHOLE-INTERVAL falsifiability WITH +/-0.30 at.% EDS composition tolerance margin
        # using IDENTICAL frozen JSON precision (6-decimal kappa, 3-decimal Q90 & RMSE)
        comp_margin = 0.30
        q90_frozen = round(ens_q90, 3)
        rmse_frozen = round(ens_rmse, 3)
        kappa_frozen = round(kappa_per_K, 6)
        xc_nom_frozen = kappa_frozen * ms_nom
        grid = spec["ingot_x_grid"]
        top_lo, top_hi = float(grid[-2]), float(grid[-1])
        if top_lo <= xc_nom_frozen + q90_frozen + comp_margin:
            raise RuntimeError(
                f"Whole-interval high-side falsifiability gate (strict > with 0.30 at.% EDS margin) failed for {spec['blind_id']}: "
                f"top interval [{top_lo}, {top_hi}] violates x5 > kappa*Ms_nom+Q90+0.30 ({xc_nom_frozen + q90_frozen + comp_margin:.6f})"
            )
        # Enumerate nominal interval verdicts for all 5 adjacent brackets [grid[i], grid[i+1]] using identical frozen precision.
        # Note: [0.0, x_1] is strictly governed by the Left-Censored Branch (never Rules 3-5 with x=0 host).
        interval_verdicts = []
        for i_g in range(len(grid) - 1):
            a_x, b_x = float(grid[i_g]), float(grid[i_g + 1])
            if i_g == 0:
                v_lbl = "left_censored_falsification" if b_x < xc_nom_frozen - q90_frozen else "left_censored_bisect_x1_over_2"
            elif b_x < xc_nom_frozen - q90_frozen:
                v_lbl = "low_side_falsification"
            elif a_x > xc_nom_frozen + q90_frozen:
                v_lbl = "high_side_falsification"
            elif not (b_x < xc_nom_frozen - rmse_frozen or a_x > xc_nom_frozen + rmse_frozen):
                v_lbl = "strong_confirmation"
            else:
                v_lbl = "consistent_q90"
            interval_verdicts.append({"interval": [a_x, b_x], "nominal_verdict": v_lbl})

        chi_h = hd["host_chi_mean"]
        t0_chi_pred = float(t0_slope * chi_h + t0_intercept)
        fam_t0 = t0_fam_stats.get(spec["alloy_family"])
        if fam_t0 and fam_t0["count"] >= 3:
            t0_est = 0.5 * (t0_chi_pred + float(fam_t0["mean"]))
            t0_lo = max(110.0, min(t0_est - 30.0, float(fam_t0["min"])))
            t0_hi = max(t0_est + 30.0, float(fam_t0["mean"]) + float(fam_t0["std"]))
        else:
            t0_est = t0_chi_pred
            t0_lo = max(110.0, t0_chi_pred - t0_resid_sd)
            t0_hi = t0_chi_pred + t0_resid_sd

        ingot_rows = []
        for idx, x_val in enumerate(grid, start=1):
            formula = _make_ingot_formula(spec["host_formula"], spec["dopant_species"], spec["replaced_species"], x_val)
            xi = x_val / ens_mean
            if x_val == 0.0:
                pred_cls = "Host_MT"
                expected_sig = "First-order DSC MT peak + freq-indep DMA E' dip; measures Ms_host_exp for conditional xc_cond."
            elif xi <= 0.55:
                pred_cls = "MT"
                expected_sig = "Distinct first-order DSC MT peak (depressed relative to x=0) and freq-indep DMA anomaly."
            elif xi < 0.85:
                pred_cls = "MT_or_Crossover"
                expected_sig = "Weakened/broadened MT peak or incipient STG crossover."
            elif xi <= 1.25:
                pred_cls = "Boundary_Crossover_or_STG"
                expected_sig = "Near-critical M/STG boundary: suppressed DSC peak; emergence of VF DMA dispersion."
            elif x_val <= ens_mean + ens_q90:
                pred_cls = "STG"
                expected_sig = "Pure strain glass inside expected upper band: DSC <1.5 J/g, DMA dispersion >=3 K, VF R2>=0.98."
            else:
                pred_cls = "STG_Falsification_Probe"
                expected_sig = (
                    "High-x falsification probe (> kappa*Ms_nom + 3.058 + 0.30): expected pure STG; "
                    "contributes to high-side bracketed or right-censored falsification ONLY when no lower-x "
                    "primary MT->VF-STG crossing has occurred (see Section 4 non-monotonic MT re-entry precedence)."
                )

            ingot_rows.append(
                {
                    "ingot_id": f"{spec['blind_id']}_I{idx}",
                    "formula_raw": formula,
                    "x_at_pct": float(x_val),
                    "xi_nominal": round(xi, 3),
                    "predicted_phase_class": pred_cls,
                    "expected_signature": expected_sig,
                    "composition_features": {k: round(v, 4) for k, v in featurize_composition(formula).items()},
                }
            )

        targets_out.append(
            {
                **spec,
                "descriptors": {
                    "host_Tm_mean_K": round(hd["host_Tm_mean_K"], 2),
                    "host_G_mean_GPa": round(hd["host_G_mean_GPa"], 2),
                    "host_chi_mean": round(chi_h, 4),
                    "host_delta_r": round(hd["host_delta_r"], 5),
                    "host_Ms_over_Tm": round(ms_tm, 5),
                    "dopant_r_rel_mismatch": round(hd["dopant_r_rel_mismatch"], 5),
                    "dopant_ea_abs_diff": round(hd["dopant_ea_abs_diff"], 4),
                    "dopant_G_rel_mismatch": round(hd["dopant_G_rel_mismatch"], 5),
                    "defect_potency_proxy": round(hd["defect_potency_proxy"], 5),
                    "eshelby_r_GPa": round(er, 4),
                    "eshelby_potency_GPa": round(ep, 4),
                },
                "xc_prediction": {
                    "ensemble_mean_at_pct": round(ens_mean, 3),
                    "model_fold_dispersion_sd_at_pct": round(disp_sd, 3),
                    "ensemble_lofo_rmse_at_pct": round(ens_rmse, 3),
                    "empirical_q90_low_at_pct": round(max(0.2, ens_mean - ens_q90), 2),
                    "empirical_q90_high_at_pct": round(ens_mean + ens_q90, 2),
                    "individual_laws_at_pct": {k: round(v, 3) for k, v in law_preds.items()},
                    "conditional_Ms_sensitivity_at_pct_per_K": round(kappa_per_K, 6),
                    "conditional_formula_rule": f"xc_cond_at_pct = {kappa_per_K:.6f} * Ms_host_exp_K",
                },
                "falsifiability_check": {
                    "x_max_at_pct": float(max(grid)),
                    "top_interval_lower_at_pct": top_lo,
                    "eds_composition_margin_at_pct": comp_margin,
                    "approx_display_max_host_Ms_nominal_grid_K": round(
                        float((top_lo - q90_frozen - comp_margin) / kappa_frozen), 2
                    ),
                    "approx_display_note": "Informative 2-decimal display only; authoritative Stage-0 gating ALWAYS evaluates exact x_5 > kappa_frozen * Ms_host_exp + 3.058 + 0.30 via evaluate_stage0_gate().",
                    "max_preregistered_x6_at_pct": float(spec["max_preregistered_x6_at_pct"]),
                    "top_interval_strictly_exceeds_xc_plus_q90_plus_margin": bool(
                        top_lo > xc_nom_frozen + q90_frozen + comp_margin
                    ),
                    "right_censored_all_mt_falsifies": bool(float(max(grid)) > xc_nom_frozen + q90_frozen + comp_margin),
                    "left_censored_x1_falsifies": bool(float(grid[1]) < xc_nom_frozen - q90_frozen),
                    "adjacent_interval_verdicts": interval_verdicts,
                },
                "T0_expectation": {
                    "estimated_T0_at_xc_K": round(t0_est, 1),
                    "expected_T0_window_K": [round(t0_lo, 1), round(t0_hi, 1)],
                    "recommended_dma_scan_K": [100.0, 450.0],
                },
                "ingot_matrix": ingot_rows,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "StrainGlassDB-BlindDMA-v2.10",
        "preregistration_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "FROZEN_BLIND_V2_10_AWAITING_STAGE0_HOST_GATE",
        "authoritative_executable_scorer": "src/strainglassdb/blind_scoring.py (evaluate_stage0_gate & score_blind_series)",
        "stage0_host_go_nogo_gate": {
            "required_before_melting_doped_ingots": True,
            "host_Ms_measurable_required": True,
            "host_Af_max_K": 440.0,
            "dma_equipment_ceiling_K": 450.0,
            "host_secondary_phase_max_vol_pct": 5.0,
            "beta_ti_oxygen_max_at_pct": 0.2,
            "beta_ti_quench_to_dma_max_hours": 24.0,
            "eds_composition_margin_at_pct": 0.30,
            "authoritative_precision_basis": "Use exact 6-decimal conditional_Ms_sensitivity_at_pct_per_K (kappa) and 3-decimal falsification_tol_at_pct (Q90=3.058 at.%) / strong_confirmation_tol_at_pct (RMSE=2.214 at.%) from this frozen JSON across nominal checks, Stage-0 gating, Markdown tables, and final unblinded scoring.",
            "conditional_grid_verification_rule": "Verify STRICT inequality x_5 > kappa * Ms_host_exp + Q90 + 0.30 prior to melting doped ingots using authoritative frozen JSON precision (guaranteeing x_5_meas > U even at exact -0.30 at.% EDS deviation). If x_5 <= U + 0.30 (where U = kappa * Ms_host_exp + 3.058), deterministically shift [x_5, x_6] to [x_5_new, x_6_new] = [ceil_0.5(U + 0.50), ceil_0.5(U + 0.50) + 3.0] IF AND ONLY IF x_6_new <= max_preregistered_x6_at_pct (BLD_001: 15.0, BLD_002: 12.0, BLD_003: 14.0, BLD_004: 14.0 at.%); otherwise deterministically flag Host_Stage0_GridInsufficient prior to melting doped alloys.",
            "failure_disposition": "Flag series as Host_Stage0_OutOfDomain prior to doped synthesis if host fails Ms/Af/single-phase gates; conditional xc_cond is never evaluated without a verified host Ms_host_exp.",
        },
        "literature_novelty_audit": {
            "source": "Curated StrainGlassDB (157 source rows / 156 unique DOIs, 469 samples, 30 xc series) + OpenAlex 930-work 'strain glass' literature corpus query",
            "curated_and_openalex_prior_stg_boundary_hits": 0,
        },
        "lab_equipment_profile": {
            "dma_min_temp_K": 100.0,
            "dma_max_temp_K": 450.0,
            "dma_frequencies_Hz": [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            "cooling_rate_K_per_min": 2.0,
            "auxiliary_characterization": ["DSC (10 K/min, 450->120 K)", "RT XRD", "SEM/EDS matrix composition & phase fraction"],
        },
        "provenance_checksums_sha256": {
            "data/curated/systems_xc.csv": _sha256_file(CURATED_DIR / "systems_xc.csv"),
            "data/curated/samples.csv": _sha256_file(CURATED_DIR / "samples.csv"),
            "src/strainglassdb/elements.py": _sha256_file(PROJECT_ROOT / "src" / "strainglassdb" / "elements.py"),
            "src/strainglassdb/featurize.py": _sha256_file(PROJECT_ROOT / "src" / "strainglassdb" / "featurize.py"),
            "src/strainglassdb/blind_scoring.py": _sha256_file(PROJECT_ROOT / "src" / "strainglassdb" / "blind_scoring.py"),
        },
        "ensemble_lofo_calibration_track1_N27": {
            "n_series": int(len(df_pd)),
            "ensemble_oof_mae_at_pct": round(ens_mae, 3),
            "ensemble_oof_rmse_at_pct": round(ens_rmse, 3),
            "ensemble_oof_q90_abs_err_at_pct": round(ens_q90, 3),
            "strict_nested_outer_coverage_count": int(covered),
            "strict_nested_outer_coverage_rate": round(float(covered / len(df_pd)), 4),
            "size_only_lofo_q90_abs_err_at_pct": round(laws["Eshelby_Homologous_Size"]["lofo_q90_abs_err"], 3),
        },
        "frozen_model_parameters_track1_N27": {
            k: {
                "num_col": v["num_col"],
                "den_col": v["den_col"],
                "full_a": round(v["full_a"], 6),
                "full_c": round(v["full_c"], 6),
                "lofo_mae_at_pct": round(v["lofo_mae"], 3),
                "lofo_rmse_at_pct": round(v["lofo_rmse"], 3),
                "lofo_q90_abs_err_at_pct": round(v["lofo_q90_abs_err"], 3),
            }
            for k, v in laws.items()
        },
        "preregistered_evaluation_criteria": {
            "stg_confirmation_criteria": {
                "dsc_latent_heat_threshold_J_per_g": 1.5,
                "dma_min_dispersion_K_0p2_to_20Hz": 3.0,
                "vf_formula": "omega = omega_0 * exp(-E_a / (k_B * (T_g - T_0)))",
                "vf_Ea_positive_required": True,
                "vf_vs_arrhenius_residual_domain": "ln(omega) vs measured T_g(omega) across all 7 frequencies (n=7); AIC = n*ln(RSS/n) + 2*k (k_VF=3 vs k_Arr=2)",
                "vogel_fulcher_min_r2_ln_omega": 0.98,
                "vogel_fulcher_beats_arrhenius_rmse_and_aic_required": True,
                "physical_Tg_minus_T0_range_K": [1.0, 150.0],
                "secondary_phase_max_vol_pct": 5.0,
            },
            "strong_confirmation_tol_at_pct": round(ens_rmse, 3),
            "falsification_tol_at_pct": round(ens_q90, 3),
            "authoritative_reference_function": "src/strainglassdb/blind_scoring.py::score_blind_series",
            "measured_composition_basis": "Operates ONLY on all qualified single-phase doped ingots (x > 0; x = 0 host excluded) completing both Section 3.4 scans (DSC 450->120 K and DMA 450->100 K; no active-signal exclusion of flat scans), sorted by EDS x_meas and classified exhaustively into {MacroMT, VF_STG, Non_VF_NoMT}. Rules 1 and 2 always take strict precedence over Rules 3-6; any primary crossing binds strictly to the lowest-x (first) VF_STG ingot at index j* (ignoring higher-x MT re-entry/oscillations).",
            "verdict_priority_order": [
                "1. Rule 1: Out_of_Domain (Stage-0 fail / missing host Ms returns xc_cond=None before evaluating xc_cond; or m=0 / duplicate x_meas with conflicting states)",
                "2. Rule 2: Left_Censored_Branch (if lowest qualified doped ingot s_(1) == VF_STG; returns non-terminal Awaiting_Bisection_Ingot until single x_1/2 ingot is tested)",
                "3. Rules 3-5: Primary crossing at lowest-x VF_STG index j*>=2 (Out_of_Domain if immediately preceding s_(j*-1)==Non_VF_NoMT; else Strong_Confirmation > Consistent > Bracketed_Falsification on [x_(j*-1), x_(j*)])",
                "4. Rule 6: Zero VF_STG anywhere -> Out_of_Domain if any qualified doped ingot is Non_VF_NoMT or x_(m) <= xc_cond + 3.058; else Right_Censored_Falsification",
            ],
            "interval_and_censoring_rules": {
                "rule_1_validity": "Host fails Stage-0 or Ms_host_exp is missing/non-finite -> immediately return Out_of_Domain with xc_cond=None before evaluating conditional predictions; otherwise m=0 qualified doped ingots or duplicate x_meas with conflicting states / invalid x_meas<=0 -> Out_of_Domain.",
                "rule_2_left_censored": "If s_(1)==VF_STG (takes strict precedence over any higher-x re-entry): if x_(1) < xc_cond - 3.058 -> Left_Censored_Falsification; else return non-terminal Awaiting_Bisection_Ingot until 1 bisecting ingot at x_1/2 is tested: if failed/Non_VF_NoMT/inverted (x_1/2_meas <= 0 or >= x_(1)) -> Out_of_Domain; if VF_STG with x_1/2_meas < xc_cond - 3.058 -> Left_Censored_Falsification; if VF_STG with x_1/2_meas >= xc_cond - 3.058 -> terminal Left_Censored_UnderResolved; if MacroMT with 0 < x_1/2_meas < x_(1) -> score [x_1/2_meas, x_(1)] via Rules 3-5.",
                "rules_3_to_5_primary_crossing": "If s_(1)!=VF_STG and lowest-x VF_STG occurs at index j*>=2: if immediately preceding s_(j*-1)==Non_VF_NoMT -> Out_of_Domain (non-adjacent Non_VF_NoMT at indices < j*-1 does not block); else score [x_(j*-1), x_(j*)] exclusively: Rule 3 Strong_Confirmation (overlaps xc_cond +/- 2.214), Rule 4 Consistent (not Rule 3 and overlaps xc_cond +/- 3.058), Rule 5 Bracketed_Falsification (strictly outside xc_cond +/- 3.058).",
                "rule_6_no_vf_stg": "If zero VF_STG occurs across S_doped: if ANY qualified doped ingot is Non_VF_NoMT -> Out_of_Domain; else (all MacroMT) if highest x_(m) > xc_cond + 3.058 -> Right_Censored_Falsification, else Out_of_Domain.",
            },
        },
        "blind_series": targets_out,
    }

    canonical_text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    PRED_JSON.write_text(canonical_text, encoding="utf-8")
    digest = _sha256_file(PRED_JSON)
    SEAL_FILE.write_text(f"{digest}  results/blind_dma_predictions.json\n", encoding="utf-8")
    _write_protocol_from_frozen(payload, digest)
    _plot_blind_preregistration_v2(df_pd, laws, targets_out, ens_q90, FIG_DIR / "fig6_blind_dma_preregistration.png")

    print(
        json.dumps(
            {
                "status": "FROZEN_V2_10",
                "sha256": digest,
                "n_series": len(targets_out),
                "n_baseline_ingots": sum(len(t["ingot_matrix"]) for t in targets_out),
                "ensemble_lofo_q90_at_pct": round(ens_q90, 3),
                "size_only_lofo_q90_at_pct": round(laws["Eshelby_Homologous_Size"]["lofo_q90_abs_err"], 3),
                "strict_nested_outer_coverage": f"{covered}/{len(df_pd)}",
                "all_series_whole_interval_high_falsifiable_with_margin": all(
                    t["falsifiability_check"]["top_interval_strictly_exceeds_xc_plus_q90_plus_margin"] for t in targets_out
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def verify_seal() -> bool:
    if not PRED_JSON.exists() or not SEAL_FILE.exists():
        print("FAIL: blind_dma_predictions.json or .sha256 seal missing.", file=sys.stderr)
        return False
    expected = SEAL_FILE.read_text(encoding="utf-8").strip().split()[0]
    actual = _sha256_file(PRED_JSON)
    if expected != actual:
        print(f"FAIL: SHA-256 mismatch!\n  Expected: {expected}\n  Actual:   {actual}", file=sys.stderr)
        return False
    print(f"PASS: SHA-256 seal verified ({actual})")
    return True


def replot_from_frozen() -> None:
    if not verify_seal():
        sys.exit(1)
    payload = json.loads(PRED_JSON.read_text(encoding="utf-8"))
    df_x = pd.read_csv(PROC_DIR / "systems_xc_features.csv")
    df_pd = df_x[df_x["defect_mechanism"] == "point_defect"].copy().reset_index(drop=True)
    laws = {
        k: {
            "full_a": v["full_a"],
            "full_c": v["full_c"],
            "lofo_rmse": v["lofo_rmse_at_pct"],
            "lofo_q90_abs_err": v["lofo_q90_abs_err_at_pct"],
        }
        for k, v in payload["frozen_model_parameters_track1_N27"].items()
    }
    q90_band = payload["ensemble_lofo_calibration_track1_N27"]["ensemble_oof_q90_abs_err_at_pct"]
    _plot_blind_preregistration_v2(df_pd, laws, payload["blind_series"], q90_band, FIG_DIR / "fig6_blind_dma_preregistration.png")
    print(f"Replotted {FIG_DIR / 'fig6_blind_dma_preregistration.png'} from verified frozen JSON.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify SHA-256 sealed blind DMA predictions (v2.10).")
    parser.add_argument("--verify", action="store_true", help="Verify existing blind_dma_predictions.json against .sha256 seal.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate fig6 from existing verified frozen JSON without altering seal.")
    args = parser.parse_args()
    if args.verify:
        sys.exit(0 if verify_seal() else 1)
    if args.replot_only:
        replot_from_frozen()
        return
    generate_and_freeze()


if __name__ == "__main__":
    main()
