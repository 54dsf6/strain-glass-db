"""Unit and integration tests for StrainGlassDB schema, physics descriptors, and LOSO CV."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from strainglassdb.featurize import featurize_composition, featurize_host_dopant, featurize_systems_xc_df
from strainglassdb.loso import discover_symbolic_scaling_laws, run_loso_regression
from strainglassdb.schema import SampleRecord, formula_to_atomic_fractions, parse_formula


def test_formula_parser_standard_and_metallurgical() -> None:
    c1 = parse_formula("Ti48.5Ni51.5")
    assert math.isclose(c1["Ti"], 48.5)
    assert math.isclose(c1["Ni"], 51.5)

    c2 = parse_formula("Ti50(Pd42Cr8)")
    assert math.isclose(c2["Ti"], 50.0)
    assert math.isclose(c2["Pd"], 42.0)
    assert math.isclose(c2["Cr"], 8.0)

    c3 = parse_formula("(Ti50Ni50)95Nb5")
    assert math.isclose(c3["Ti"], 47.5)
    assert math.isclose(c3["Ni"], 47.5)
    assert math.isclose(c3["Nb"], 5.0)
    fracs = formula_to_atomic_fractions("(Ti50Ni50)95Nb5")
    assert math.isclose(sum(fracs.values()), 1.0, abs_tol=1e-9)


def test_sample_schema_catches_physics_violations() -> None:
    base = dict(
        sample_id="SMP_00001",
        source_id="SRC_0001",
        doi="10.1103/physrevlett.95.205702",
        alloy_family="Ti-Ni-X",
        alloy_system="Ti-Ni",
        formula_raw="Ti48.5Ni51.5",
        defect_mechanism="point_defect",
        processing_state="solution_treated",
        phase_state="STG",
        T0_K=160.0,
        Tg_K=185.0,
        Tg_freq_Hz=1.0,
        method_T="DMA",
        evidence_location="Fig. 2, p. 2",
        evidence_quote="Vogel-Fulcher fit yields T0 = 160 K and Tg(1 Hz) = 185 K.",
        digitized_flag=False,
        confidence="high",
    )
    rec = SampleRecord.model_validate(base)
    assert rec.T0_K == 160.0

    # Violation 1: Tg <= T0
    bad_tg = {**base, "Tg_K": 150.0}
    with pytest.raises(ValidationError):
        SampleRecord.model_validate(bad_tg)

    # Violation 2: Composition does not sum to 100 at.%
    bad_formula = {**base, "formula_raw": "Ti50Ni30"}
    with pytest.raises(ValidationError):
        SampleRecord.model_validate(bad_formula)

    # Violation 3: Tg without frequency
    bad_freq = {**base, "Tg_freq_Hz": None}
    with pytest.raises(ValidationError):
        SampleRecord.model_validate(bad_freq)


def test_physics_descriptors_tini_fe() -> None:
    f_tini = featurize_composition("Ti50Ni50")
    assert math.isclose(f_tini["ea_mean"], 7.0, abs_tol=1e-6)
    assert f_tini["H_mix_kJ_mol"] == pytest.approx(-35.0, abs=1e-6)
    assert f_tini["delta_r"] > 0.05

    hd = featurize_host_dopant("Ti50Pd50", dopant_species="Cr", replaced_species="Pd")
    assert hd["dopant_ea_abs_diff"] == pytest.approx(4.0)
    assert hd["dopant_r_rel_mismatch"] > 0.08
    assert hd["defect_potency_proxy"] > 0.0


def test_loso_and_symbolic_law_recovery() -> None:
    rows = [
        ("Ti-Ni-X", "Ti-Ni-Fe", "Ti50Ni50", "Fe", "Ni", 330.0),
        ("Ti-Ni-X", "Ti-Ni-Co", "Ti50Ni50", "Co", "Ni", 330.0),
        ("Ti-Ni-X", "Ti-Ni-Cr", "Ti50Ni50", "Cr", "Ni", 330.0),
        ("Ti-Pd-X", "Ti-Pd-Cr", "Ti50Pd50", "Cr", "Pd", 810.0),
        ("Ti-Pd-X", "Ti-Pd-Fe", "Ti50Pd50", "Fe", "Pd", 810.0),
        ("Fe-Pd", "Fe-Pd", "Fe70Pd30", "Pd", "Fe", 270.0),
    ]
    df = featurize_systems_xc_df(
        pd.DataFrame(
            rows,
            columns=["alloy_family", "alloy_system", "host_formula", "dopant_species", "replaced_species", "parent_Ms_K"],
        )
    )
    df["xc_at_pct"] = 0.002 * df["parent_Ms_K"] / (df["defect_potency_proxy"] + 0.02)

    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    res = run_loso_regression(
        df,
        feature_cols=["parent_Ms_K", "defect_potency_proxy", "dopant_r_rel_mismatch"],
        target_col="xc_at_pct",
        group_col="alloy_system",
        models={
            "Ridge": Ridge(alpha=1.0),
            "RandomForest": RandomForestRegressor(n_estimators=50, max_depth=4, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=50, max_depth=2, random_state=42),
        },
        compute_shap=True,
    )
    assert len(res) == 3
    assert all(r.n_groups == 6 for r in res)

    sym = discover_symbolic_scaling_laws(
        df,
        feature_cols=["parent_Ms_K", "defect_potency_proxy"],
        target_col="xc_at_pct",
        group_col="alloy_system",
        top_k=3,
    )
    assert sym.iloc[0]["family"] == "ratio_2d"
    assert sym.iloc[0]["loso_r2"] > 0.999


def test_hmix_keys_sorted_and_tb_featurizes() -> None:
    from strainglassdb.elements import _HMIX_PAIRS

    for pair in _HMIX_PAIRS:
        assert pair == tuple(sorted(pair)), f"Unsorted Miedema pair key: {pair}"
    f_tb = featurize_composition("Ni48Co5Mn20Ga25Tb2")
    assert f_tb["H_mix_coverage"] == pytest.approx(1.0)
    assert np.isfinite(f_tb["H_mix_kJ_mol"])

    hd = featurize_host_dopant("Ti50Pd50", dopant_species="Cr", replaced_species="Pd")
    assert hd["eshelby_r_GPa"] == pytest.approx(hd["host_G_mean_GPa"] * hd["dopant_r_rel_mismatch"])
    assert hd["eshelby_potency_GPa"] == pytest.approx(hd["host_G_mean_GPa"] * hd["defect_potency_proxy"])

    # Verify non-metallic interstitial C (G=50 GPa) is excluded from metallic shear modulus average
    f_c = featurize_composition("Fe85Ni5Mn4C6")
    f_noc = featurize_composition("Fe90.43Ni5.32Mn4.25")
    assert f_c["G_mean_GPa"] == pytest.approx(f_noc["G_mean_GPa"], rel=1e-3)


def test_blind_dma_preregistration_seal_and_formulas() -> None:
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pred_path = root / "results" / "blind_dma_predictions.json"
    seal_path = root / "results" / "blind_dma_predictions.sha256"
    if not pred_path.exists():
        pytest.skip("Blind DMA pre-registration file not generated yet")
    expected_hash = seal_path.read_text(encoding="utf-8").strip().split()[0]
    actual_hash = hashlib.sha256(pred_path.read_bytes()).hexdigest()
    assert actual_hash == expected_hash
    payload = json.loads(pred_path.read_text(encoding="utf-8"))
    assert len(payload["blind_series"]) == 4
    total_ingots = 0
    for s in payload["blind_series"]:
        for ing in s["ingot_matrix"]:
            fracs = formula_to_atomic_fractions(ing["formula_raw"])
            assert math.isclose(sum(fracs.values()), 1.0, abs_tol=1e-9)
            total_ingots += 1
    assert total_ingots == 24


def test_blind_scoring_exhaustive_counterexamples() -> None:
    from strainglassdb.blind_scoring import evaluate_stage0_gate, score_blind_series

    # 1. Zero-measure equality point BLD_001 Ms = 321375 / 904 K must trigger shift (strict >)
    g_eq = evaluate_stage0_gate(
        ms_host_exp_K=321375.0 / 904.0,
        af_host_exp_K=390.0,
        host_single_phase_ok=True,
        kappa_frozen=0.014464,
        nominal_x5=8.5,
        nominal_x6=11.0,
        max_preregistered_x6=15.0,
    )
    assert g_eq["status"] == "PASS_SHIFTED" and g_eq["active_top_interval"] == [9.0, 12.0]

    # 2. BLD_001 at 355.50 K passes nominal (8.5 > 8.499952) despite rounded display 355.5
    g_3555 = evaluate_stage0_gate(
        ms_host_exp_K=355.50,
        af_host_exp_K=390.0,
        host_single_phase_ok=True,
        kappa_frozen=0.014464,
        nominal_x5=8.5,
        nominal_x6=11.0,
        max_preregistered_x6=15.0,
    )
    assert g_3555["status"] == "PASS_NOMINAL"

    # 3. BLD_004 at 323.0 K passes nominal (11.0 > 10.999211)
    g_bld4 = evaluate_stage0_gate(
        ms_host_exp_K=323.0,
        af_host_exp_K=360.0,
        host_single_phase_ok=True,
        kappa_frozen=0.023657,
        nominal_x5=11.0,
        nominal_x6=14.0,
        max_preregistered_x6=14.0,
    )
    assert g_bld4["status"] == "PASS_NOMINAL"

    # 4. Double-oscillating re-entry on BLD_002 (340 K): Rule 2 takes strict precedence -> Left_Censored_Falsification
    r_osc = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[
            {"x_meas": 1.20, "state": "VF_STG"},
            {"x_meas": 2.50, "state": "MacroMT"},
            {"x_meas": 4.00, "state": "VF_STG"},
            {"x_meas": 7.00, "state": "VF_STG"},
            {"x_meas": 9.50, "state": "MacroMT"},
        ],
        bisect_ingot={"qualified_single_phase": True, "x_meas": 0.25, "state": "VF_STG"},
    )
    assert r_osc["verdict"] == "Left_Censored_Falsification"

    # 5. Flat non-transforming parent ingot (Non_VF_NoMT) at 4.00 with rest MacroMT -> Out_of_Domain
    r_flat = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[
            {"x_meas": 1.00, "state": "MacroMT"},
            {"x_meas": 2.50, "state": "MacroMT"},
            {"x_meas": 4.00, "state": "Non_VF_NoMT"},
            {"x_meas": 7.00, "state": "MacroMT"},
            {"x_meas": 9.50, "state": "MacroMT"},
        ],
    )
    assert r_flat["verdict"] == "Out_of_Domain"

    # 6. Non-adjacent Non_VF_NoMT at 1.00 followed by MacroMT 2.50/4.00 -> VF_STG 7.00 -> bracket [4.00, 7.00] Strong_Confirmation
    r_nonadj = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[
            {"x_meas": 1.00, "state": "Non_VF_NoMT"},
            {"x_meas": 2.50, "state": "MacroMT"},
            {"x_meas": 4.00, "state": "MacroMT"},
            {"x_meas": 7.00, "state": "VF_STG"},
        ],
    )
    assert r_nonadj["verdict"] == "Strong_Confirmation" and r_nonadj["primary_bracket"] == [4.0, 7.0]

    # 7. Inverted bisection x_1/2_meas=0.80 >= x1=0.70 -> Out_of_Domain
    r_inv = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[{"x_meas": 0.70, "state": "VF_STG"}],
        bisect_ingot={"qualified_single_phase": True, "x_meas": 0.80, "state": "MacroMT"},
    )
    assert r_inv["verdict"] == "Out_of_Domain"

    # 8. All MacroMT (incl. Crossover) above Q90 -> Right_Censored_Falsification; capped below Q90 -> Out_of_Domain
    r_rc = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[{"x_meas": 2.50, "state": "MacroMT"}, {"x_meas": 9.50, "state": "MacroMT"}],
    )
    assert r_rc["verdict"] == "Right_Censored_Falsification"
    r_cap = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[{"x_meas": 2.50, "state": "MacroMT"}, {"x_meas": 4.00, "state": "MacroMT"}],
    )
    assert r_cap["verdict"] == "Out_of_Domain"

    # 9. Stage-0 failed with missing host Ms (None or NaN) must return Out_of_Domain with xc_cond=None (no TypeError/NaN)
    r_none = score_blind_series(stage0_passed=False, kappa_frozen=0.014464, ms_host_exp_K=None, doped_ingots=[])
    assert r_none["verdict"] == "Out_of_Domain" and r_none["xc_cond"] is None
    r_nan = score_blind_series(stage0_passed=False, kappa_frozen=0.014464, ms_host_exp_K=float("nan"), doped_ingots=[])
    assert r_nan["verdict"] == "Out_of_Domain" and r_nan["xc_cond"] is None

    # 10. Pending bisection before x1/2 synthesis returns non-terminal Awaiting_Bisection_Ingot
    r_wait = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[{"x_meas": 1.20, "state": "VF_STG"}],
        bisect_ingot=None,
    )
    assert r_wait["verdict"] == "Awaiting_Bisection_Ingot"

    # 11. Boolean Ms/Af/x_meas must be strictly rejected by both Stage-0 gate and scorer (Python bool subclass of int!)
    for bad_ms, bad_af in [(False, 430.0), (True, 430.0), (340.0, False), (340.0, True), (0.0, 430.0), (-5.0, 430.0)]:
        g_bad = evaluate_stage0_gate(
            ms_host_exp_K=bad_ms,  # type: ignore[arg-type]
            af_host_exp_K=bad_af,  # type: ignore[arg-type]
            host_single_phase_ok=True,
            kappa_frozen=0.009801,
            nominal_x5=7.0,
            nominal_x6=9.5,
            max_preregistered_x6=12.0,
        )
        assert g_bad["status"] == "Host_Stage0_OutOfDomain" and g_bad["passed"] is False and g_bad["upper_q90_bound_U"] is None
    r_bool_x = score_blind_series(
        stage0_passed=True,
        kappa_frozen=0.009801,
        ms_host_exp_K=340.0,
        doped_ingots=[{"x_meas": True, "state": "MacroMT"}],
    )
    assert r_bool_x["verdict"] == "Out_of_Domain"

    # 12. Invalid/NaN/bool threshold parameters (af_max_K, q90_tol, comp_margin, rmse_tol) must fail closed
    for kw in [
        {"af_max_K": float("nan")},
        {"q90_tol": float("nan")},
        {"q90_tol": True},
        {"comp_margin": True},
        {"comp_margin": -0.1},
    ]:
        g_thr = evaluate_stage0_gate(
            ms_host_exp_K=355.50,
            af_host_exp_K=440.1,
            host_single_phase_ok=True,
            kappa_frozen=0.014464,
            nominal_x5=8.5,
            nominal_x6=11.0,
            max_preregistered_x6=15.0,
            **kw,  # type: ignore[arg-type]
        )
        assert g_thr["status"] == "Host_Stage0_OutOfDomain" and g_thr["passed"] is False
    for kw in [{"rmse_tol": float("nan")}, {"q90_tol": float("nan")}, {"rmse_tol": True}, {"rmse_tol": 4.0, "q90_tol": 3.0}]:
        r_thr = score_blind_series(
            stage0_passed=True,
            kappa_frozen=0.014464,
            ms_host_exp_K=355.50,
            doped_ingots=[{"x_meas": 8.5, "state": "MacroMT"}, {"x_meas": 11.0, "state": "VF_STG"}],
            **kw,  # type: ignore[arg-type]
        )
        assert r_thr["verdict"] == "Out_of_Domain" and r_thr["xc_cond"] is None
