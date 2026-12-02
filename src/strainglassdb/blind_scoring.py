"""Authoritative executable Stage-0 gate and blind DMA verdict scorer (StrainGlassDB v2.10).

This module is the single source of truth for prospective blind DMA gating and unblinded
series scoring. Both `results/blind_dma_predictions.json` and `docs/BLIND_DMA_PROTOCOL.md`
reference these deterministic total functions, eliminating natural-language ambiguity.
"""

from __future__ import annotations

import math
from typing import Any, Literal

DopedState = Literal["MacroMT", "VF_STG", "Non_VF_NoMT"]
VALID_DOPED_STATES: frozenset[str] = frozenset({"MacroMT", "VF_STG", "Non_VF_NoMT"})


def _as_valid_real(val: Any, *, strictly_positive: bool = True) -> float | None:
    """Return finite float rejecting bool/None/non-numeric/NaN/Inf (and <=0 when strictly_positive)."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    if strictly_positive and f <= 0.0:
        return None
    return f


def evaluate_stage0_gate(
    *,
    ms_host_exp_K: float | None,
    af_host_exp_K: float | None,
    host_single_phase_ok: bool,
    kappa_frozen: float,
    nominal_x5: float,
    nominal_x6: float,
    max_preregistered_x6: float,
    q90_tol: float = 3.058,
    comp_margin: float = 0.30,
    af_max_K: float = 440.0,
    beta_ti_controls_ok: bool = True,
) -> dict[str, Any]:
    """Deterministic Stage-0 host Go/No-Go and pre-melting grid-verification gate.

    Uses strict inequality `x_5 > kappa_frozen * ms_host_exp_K + q90_tol + comp_margin`
    so even an exact worst-case `-0.30 at.%` EDS deviation preserves `x_5_meas > U`.
    """
    ms_v = _as_valid_real(ms_host_exp_K, strictly_positive=True)
    af_v = _as_valid_real(af_host_exp_K, strictly_positive=True)
    kappa_v = _as_valid_real(kappa_frozen, strictly_positive=True)
    x5_v = _as_valid_real(nominal_x5, strictly_positive=True)
    x6_v = _as_valid_real(nominal_x6, strictly_positive=True)
    x6_max_v = _as_valid_real(max_preregistered_x6, strictly_positive=True)
    q90_v = _as_valid_real(q90_tol, strictly_positive=True)
    margin_v = _as_valid_real(comp_margin, strictly_positive=False)
    af_max_v = _as_valid_real(af_max_K, strictly_positive=True)
    if (
        ms_v is None
        or af_v is None
        or kappa_v is None
        or x5_v is None
        or x6_v is None
        or x6_max_v is None
        or q90_v is None
        or margin_v is None
        or margin_v < 0.0
        or af_max_v is None
        or af_v > af_max_v
        or host_single_phase_ok is not True
        or beta_ti_controls_ok is not True
    ):
        return {
            "status": "Host_Stage0_OutOfDomain",
            "passed": False,
            "active_top_interval": None,
            "upper_q90_bound_U": None,
        }

    u_bound = kappa_v * ms_v + q90_v
    threshold = u_bound + margin_v
    if x5_v > threshold:
        return {
            "status": "PASS_NOMINAL",
            "passed": True,
            "active_top_interval": [x5_v, x6_v],
            "upper_q90_bound_U": u_bound,
        }

    x5_new = math.ceil((u_bound + 0.50) * 2.0) / 2.0
    x6_new = x5_new + 3.0
    if x6_new <= x6_max_v:
        return {
            "status": "PASS_SHIFTED",
            "passed": True,
            "active_top_interval": [x5_new, x6_new],
            "upper_q90_bound_U": u_bound,
        }

    return {
        "status": "Host_Stage0_GridInsufficient",
        "passed": False,
        "active_top_interval": None,
        "candidate_shifted_interval": [x5_new, x6_new],
        "upper_q90_bound_U": u_bound,
    }


def _score_primary_bracket(
    x_lo: float, x_hi: float, xc_cond: float, rmse_tol: float, q90_tol: float
) -> dict[str, Any]:
    """Mutually exclusive interval scoring for a valid primary doped crossing [x_lo, x_hi]."""
    if not (x_hi < xc_cond - rmse_tol or x_lo > xc_cond + rmse_tol):
        verdict = "Strong_Confirmation"
    elif not (x_hi < xc_cond - q90_tol or x_lo > xc_cond + q90_tol):
        verdict = "Consistent"
    else:
        verdict = "Bracketed_Falsification"
    return {
        "verdict": verdict,
        "primary_bracket": [x_lo, x_hi],
        "xc_cond": xc_cond,
    }


def score_blind_series(
    *,
    stage0_passed: bool,
    kappa_frozen: float,
    ms_host_exp_K: float | None,
    doped_ingots: list[dict[str, Any]],
    bisect_ingot: dict[str, Any] | None = None,
    rmse_tol: float = 2.214,
    q90_tol: float = 3.058,
) -> dict[str, Any]:
    """Authoritative total function mapping any blind series outcome to a unique verdict.

    Domain:
    - `doped_ingots`: ALL doped ingots (`x > 0` ONLY; `x = 0` host strictly excluded) that pass
      Section 3 single-phase & composition purity (`<5 vol.%` secondary phase, no severe matrix
      depletion) and complete both Section 3.4 scans: DSC (`450 -> 120 K`) and DMA (`450 -> 100 K`).
      Every such ingot is classified into exactly one state in `{"MacroMT", "VF_STG", "Non_VF_NoMT"}`:
        * `MacroMT`: detectable first-order macroscopic MT (pure MT or Crossover retaining MT).
        * `VF_STG`: macroscopic MT absent AND all Section 3.4 Vogel-Fulcher criteria satisfied.
        * `Non_VF_NoMT`: macroscopic MT absent AND VF criteria not met (including a flat
          non-transforming parent phase, freezing below 100 K, or non-VF dispersive anomaly).
    - `bisect_ingot`: optional single conditional bisecting ingot (`nominal x_1/2`) evaluated
      ONLY when the lowest-x qualified doped ingot is already `VF_STG` and not low-side falsified
      (if omitted before bisection synthesis, returns non-terminal `Awaiting_Bisection_Ingot`).
    """
    # Rule 1(a): Stage-0 failure or missing/non-finite/non-positive/boolean host Ms or tolerances -> return BEFORE computing xc_cond
    ms_v = _as_valid_real(ms_host_exp_K, strictly_positive=True)
    kappa_v = _as_valid_real(kappa_frozen, strictly_positive=True)
    rmse_v = _as_valid_real(rmse_tol, strictly_positive=True)
    q90_v = _as_valid_real(q90_tol, strictly_positive=True)
    if (
        stage0_passed is not True
        or ms_v is None
        or kappa_v is None
        or rmse_v is None
        or q90_v is None
        or rmse_v > q90_v
    ):
        return {
            "verdict": "Out_of_Domain",
            "reason": "stage0_failed_or_invalid_host_or_tolerance_params",
            "xc_cond": None,
        }

    xc_cond = kappa_v * ms_v

    # Rule 1(b): zero qualified doped ingots
    if not doped_ingots:
        return {"verdict": "Out_of_Domain", "reason": "no_qualified_doped_ingots", "xc_cond": xc_cond}

    # Validate, sort by EDS-measured x_meas, and guard duplicate/conflicting compositions
    cleaned: list[tuple[float, str]] = []
    for ing in doped_ingots:
        x_val = _as_valid_real(ing.get("x_meas"), strictly_positive=True)
        st = str(ing.get("state", ""))
        if x_val is None or st not in VALID_DOPED_STATES:
            return {"verdict": "Out_of_Domain", "reason": "invalid_doped_ingot_record", "xc_cond": xc_cond}
        cleaned.append((x_val, st))
    cleaned.sort(key=lambda t: t[0])

    dedup: list[tuple[float, str]] = []
    for x_val, st in cleaned:
        if dedup and abs(dedup[-1][0] - x_val) <= 1e-9:
            if dedup[-1][1] != st:
                return {"verdict": "Out_of_Domain", "reason": "conflicting_states_at_identical_x_meas", "xc_cond": xc_cond}
            continue
        dedup.append((x_val, st))

    # Rule 2: Left-Censored Branch takes STRICT precedence whenever lowest-x qualified doped ingot is VF_STG
    # (never uses x=0 host as lower bound; never overridden by higher-x MT re-entry/oscillation).
    x1, s1 = dedup[0]
    if s1 == "VF_STG":
        if x1 < xc_cond - q90_v:
            return {"verdict": "Left_Censored_Falsification", "reason": "x1_below_q90_lower", "xc_cond": xc_cond}
        if bisect_ingot is None:
            return {"verdict": "Awaiting_Bisection_Ingot", "reason": "requires_single_x1_over_2_ingot", "xc_cond": xc_cond}
        if bisect_ingot.get("qualified_single_phase") is not True:
            return {"verdict": "Out_of_Domain", "reason": "bisect_ingot_failed_phase_gate", "xc_cond": xc_cond}
        xb = _as_valid_real(bisect_ingot.get("x_meas"), strictly_positive=True)
        sb = str(bisect_ingot.get("state", ""))
        if xb is None or xb >= x1 or sb not in VALID_DOPED_STATES or sb == "Non_VF_NoMT":
            return {"verdict": "Out_of_Domain", "reason": "bisect_ingot_inverted_or_non_vf", "xc_cond": xc_cond}
        if sb == "VF_STG":
            if xb < xc_cond - q90_v:
                return {"verdict": "Left_Censored_Falsification", "reason": "bisect_below_q90_lower", "xc_cond": xc_cond}
            return {"verdict": "Left_Censored_UnderResolved", "reason": "bisect_still_vf_stg_within_band", "xc_cond": xc_cond}
        # sb == "MacroMT" and 0 < xb < x1 -> valid primary doped bracket [xb, x1]
        return _score_primary_bracket(xb, x1, xc_cond, rmse_v, q90_v)

    # Rules 3–5: Primary crossing is bound STRICTLY to the FIRST (lowest-x) VF_STG ingot (index j >= 1).
    # Any higher-x non-monotonic MT re-entry at indices > j is ignored.
    vf_indices = [i for i, (_, st) in enumerate(dedup) if st == "VF_STG"]
    if vf_indices:
        j = vf_indices[0]
        if dedup[j - 1][1] != "MacroMT":
            return {"verdict": "Out_of_Domain", "reason": "lowest_vf_stg_immediately_preceded_by_non_vf_nomt", "xc_cond": xc_cond}
        return _score_primary_bracket(dedup[j - 1][0], dedup[j][0], xc_cond, rmse_v, q90_v)

    # Rule 6 vs Rule 1(e): Zero VF_STG detected anywhere in qualified doped ingots.
    if any(st == "Non_VF_NoMT" for _, st in dedup):
        return {"verdict": "Out_of_Domain", "reason": "no_vf_stg_and_non_vf_nomt_present", "xc_cond": xc_cond}
    if dedup[-1][0] > xc_cond + q90_v:
        return {"verdict": "Right_Censored_Falsification", "reason": "all_qualified_doped_macro_mt_above_q90", "xc_cond": xc_cond}
    return {"verdict": "Out_of_Domain", "reason": "all_macro_mt_but_highest_qualified_x_not_above_q90", "xc_cond": xc_cond}
