"""Physics-based compositional and host-dopant defect descriptors for StrainGlassDB."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from strainglassdb.elements import get_element, get_hmix_pair
from strainglassdb.schema import formula_to_atomic_fractions

R_GAS_KJ = 8.314462618e-3  # kJ / (mol * K)
INTERSTITIAL_NONMETALS = frozenset({"B", "C", "N", "O"})
OMEGA_HMIX_FLOOR_KJ_MOL = 0.5  # Numerical denominator floor (kJ/mol) for near-zero H_mix alloys


def featurize_composition(formula: str) -> dict[str, float]:
    """Compute standard metallurgical & elastic-disorder descriptors from an alloy formula."""
    fracs = formula_to_atomic_fractions(formula)
    els = list(fracs.keys())
    c = np.array([fracs[e] for e in els], dtype=float)
    props = [get_element(e) for e in els]

    ea = np.array([p.ea for p in props], dtype=float)
    r = np.array([p.r_pm for p in props], dtype=float)
    chi = np.array([p.chi_pauling for p in props], dtype=float)
    G = np.array([p.G_GPa for p in props], dtype=float)
    B = np.array([p.B_GPa for p in props], dtype=float)
    Tm = np.array([p.Tm_K for p in props], dtype=float)
    mass = np.array([p.mass for p in props], dtype=float)

    ea_mean = float(np.sum(c * ea))
    ea_std = float(np.sqrt(np.sum(c * (ea - ea_mean) ** 2)))

    r_mean = float(np.sum(c * r))
    delta_r = float(np.sqrt(np.sum(c * (1.0 - r / r_mean) ** 2)))

    chi_mean = float(np.sum(c * chi))
    delta_chi = float(np.sqrt(np.sum(c * (chi - chi_mean) ** 2)))

    # Exclude non-metallic interstitials (B, C, N, O) and zero-modulus species from metallic elastic averages
    metal_mask = np.array(
        [(el not in INTERSTITIAL_NONMETALS) and (g_val > 0.0) for el, g_val in zip(els, G)],
        dtype=bool,
    )
    if np.any(metal_mask):
        c_m = c[metal_mask] / np.sum(c[metal_mask])
        G_m = G[metal_mask]
        B_m = B[metal_mask]
        G_mean = float(np.sum(c_m * G_m))
        B_mean = float(np.sum(c_m * B_m))
        delta_G = float(np.sqrt(np.sum(c_m * (1.0 - G_m / G_mean) ** 2))) if G_mean > 0 else 0.0
    else:
        G_mean, B_mean, delta_G = 0.0, 0.0, 0.0

    Tm_mean = float(np.sum(c * Tm))
    mass_mean = float(np.sum(c * mass))

    # Ideal configurational entropy in units of R
    S_mix_R = float(-np.sum(c * np.log(np.clip(c, 1e-12, 1.0))))
    S_mix_kJ = S_mix_R * R_GAS_KJ

    # Miedema pairwise mixing enthalpy: Delta H_mix = 4 * sum_{i<j} c_i c_j Delta H_ij
    h_mix = 0.0
    total_pair_w = 0.0
    covered_pair_w = 0.0
    for i in range(len(els)):
        for j in range(i + 1, len(els)):
            w = 4.0 * c[i] * c[j]
            total_pair_w += w
            hij = get_hmix_pair(els[i], els[j])
            if hij is not None:
                h_mix += w * hij
                covered_pair_w += w
    h_coverage = float(covered_pair_w / total_pair_w) if total_pair_w > 0 else 1.0

    # Yang-Zhang Omega parameter: Tm * Delta S_mix / max(|Delta H_mix|, 0.5 kJ/mol)
    omega = float((Tm_mean * S_mix_kJ) / max(abs(h_mix), OMEGA_HMIX_FLOOR_KJ_MOL))

    return {
        "n_elements": float(len(els)),
        "ea_mean": ea_mean,
        "ea_std": ea_std,
        "r_mean_pm": r_mean,
        "delta_r": delta_r,
        "chi_mean": chi_mean,
        "delta_chi": delta_chi,
        "G_mean_GPa": G_mean,
        "B_mean_GPa": B_mean,
        "delta_G": delta_G,
        "Tm_mean_K": Tm_mean,
        "mass_mean_u": mass_mean,
        "S_mix_R": S_mix_R,
        "H_mix_kJ_mol": float(h_mix),
        "H_mix_coverage": h_coverage,
        "Omega_param": omega,
    }


def featurize_host_dopant(
    host_formula: str,
    dopant_species: str,
    replaced_species: str | None = None,
) -> dict[str, float]:
    """Compute host-level and dopant-potency descriptors for series-level x_c scaling laws."""
    host_feats = featurize_composition(host_formula)
    host_fracs = formula_to_atomic_fractions(host_formula)
    dop = get_element(dopant_species.strip())

    if replaced_species and isinstance(replaced_species, str) and replaced_species.strip():
        ref = get_element(replaced_species.strip())
        ref_r = ref.r_pm
        ref_ea = ref.ea
        ref_chi = ref.chi_pauling
        ref_G = ref.G_GPa
    else:
        ref_r = host_feats["r_mean_pm"]
        ref_ea = host_feats["ea_mean"]
        ref_chi = host_feats["chi_mean"]
        ref_G = host_feats["G_mean_GPa"]

    r_mismatch = abs(dop.r_pm - ref_r) / max(ref_r, 1e-6)
    ea_diff = abs(dop.ea - ref_ea)
    chi_diff = abs(dop.chi_pauling - ref_chi)
    G_mismatch = abs(dop.G_GPa - ref_G) / max(ref_G, 1e-6) if (dop.G_GPa > 0 and ref_G > 0) else 0.0

    # Weighted mixing enthalpy of dopant with host elements
    h_dop_host = 0.0
    for h_el, h_c in host_fracs.items():
        hij = get_hmix_pair(dop.symbol, h_el)
        if hij is not None:
            h_dop_host += h_c * hij

    # Composite dimensionless local-strain + electronic defect potency proxy
    defect_potency = math.sqrt(r_mismatch**2 + (0.05 * ea_diff) ** 2 + (0.1 * chi_diff) ** 2)

    # Eshelby elastic random-stress field proxies: local stress scale ~ G_host * misfit (GPa)
    host_G = host_feats["G_mean_GPa"]
    eshelby_r_GPa = host_G * r_mismatch
    eshelby_potency_GPa = host_G * defect_potency
    eshelby_total_r_GPa = host_G * (r_mismatch + host_feats["delta_r"])

    out: dict[str, float] = {f"host_{k}": v for k, v in host_feats.items()}
    out.update(
        {
            "dopant_r_pm": dop.r_pm,
            "dopant_ea": dop.ea,
            "dopant_chi": dop.chi_pauling,
            "dopant_r_rel_mismatch": float(r_mismatch),
            "dopant_ea_abs_diff": float(ea_diff),
            "dopant_chi_abs_diff": float(chi_diff),
            "dopant_G_rel_mismatch": float(G_mismatch),
            "dopant_Hmix_with_host": float(h_dop_host),
            "defect_potency_proxy": float(defect_potency),
            "eshelby_r_GPa": float(eshelby_r_GPa),
            "eshelby_potency_GPa": float(eshelby_potency_GPa),
            "eshelby_total_r_GPa": float(eshelby_total_r_GPa),
        }
    )
    return out


def featurize_samples_df(df: pd.DataFrame) -> pd.DataFrame:
    """Attach compositional physics descriptors to a curated samples DataFrame."""
    if df.empty:
        return df.copy()
    feat_rows: list[dict[str, Any]] = []
    for formula in df["formula_raw"].astype(str):
        feat_rows.append(featurize_composition(formula))
    feat_df = pd.DataFrame(feat_rows, index=df.index)
    return pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)


def featurize_systems_xc_df(df: pd.DataFrame) -> pd.DataFrame:
    """Attach host-dopant physics descriptors to a curated systems_xc DataFrame."""
    if df.empty:
        return df.copy()
    feat_rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rep = row.get("replaced_species")
        rep_str = None if pd.isna(rep) else str(rep).strip()
        feat_rows.append(
            featurize_host_dopant(
                host_formula=str(row["host_formula"]),
                dopant_species=str(row["dopant_species"]),
                replaced_species=rep_str or None,
            )
        )
    feat_df = pd.DataFrame(feat_rows, index=df.index)
    out = pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)
    if "parent_Ms_K" in out.columns:
        out["host_Ms_over_Tm"] = out["parent_Ms_K"].astype(float) / np.maximum(out["host_Tm_mean_K"].astype(float), 1.0)
        out["host_Ms_over_G"] = out["parent_Ms_K"].astype(float) / np.maximum(out["host_G_mean_GPa"].astype(float), 1.0)
    if "parent_Ms_K" in out.columns and "dMs_dx_K_per_atpct" in out.columns:
        dms = pd.to_numeric(out["dMs_dx_K_per_atpct"], errors="coerce")
        out["thermo_Ms_over_dMs"] = np.where(dms > 0, out["parent_Ms_K"].astype(float) / dms, np.nan)
    return out
