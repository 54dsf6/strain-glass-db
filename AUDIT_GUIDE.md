# StrainGlassDB — Independent Agent Audit & Verification Guide

> **Bundle Version**: `2026-12-02-v2.10`  
> **Intended Audience**: Independent reviewing agent or human peer reviewer conducting a critical audit of data provenance, physics modeling, leakage prevention, statistical rigor, and blind-test pre-registration.

---

## 1. Executive Snapshot (What Is Claimed vs. Scope Boundaries)

**StrainGlassDB** is a provenance-audited experimental database and leak-free ML / symbolic scaling-law pipeline for **metallic ferroelastic strain glass (STG) alloys**:

- **Curated Database (`data/curated/`)**:
  - `sources.csv`: **157 source records / 156 unique DOIs** (`107 extracted`, `26 excluded_non_exp`, `10 excluded_out_of_scope`, `14 pending` without local PDF).
  - `samples.csv`: **469 records** (`SMP_00001`–`SMP_00469`) across **107 papers**, **9 alloy families**, **50 unified chemical systems** (`320 point_defect` Track-1; `149` Track-2), with explicit `series_id`, `stg_evidence_tier`, `Ms_branch`, and `Ms_scan_mode`.
  - `systems_xc.csv`: **30 critical-doping series** (`XC_001`–`XC_030`: `21` Track-1 `core_vf_clean` defined by `point_defect` + `mt_vanishing_to_vf_stg` + upper endpoint strictly `STG & vf_confirmed` [noting `XC_007, XC_023, XC_024` use literature-anchored host $M_s$ and `XC_011, XC_012, XC_026` have `Crossover` lower endpoints retaining detectable MT], `27` Track-1 `point_defect`, `3` Track-2) across **6 alloy families**, with explicit `boundary_type`, `x_ref_at_pct`, `[x_mt_max, x_stg_min]`, conservative bracket-covering `xc_uncertainty_at_pct`, `host_ms_source`, and same-series sample foreign keys.
  - `elastocaloric.csv`: **55 records** (`ECE_001`–`ECE_055`) across **26 independent papers**.
- **Four Core Empirical Findings (v2.10)**:
  1. **Six-Tier Extrapolation Ladder (`results/week3_leakage_ablation.csv`, `fig1`)**: Composition-only RF contrasting a non-grouped baseline (`Random 5-Fold`) against five non-strictly-nested group holdout axes — `Formula-Grouped`, `True Leave-One-Source (LOGO, zero DOI overlap)`, `LOSO (System, zero composition overlap)`, `Leave-One-BaseSystem`, and `LOFO (Family)` (`MT vs STG` AUC `0.90 -> 0.44`; `T0` $R^2$ `+0.53 -> -0.45`, alongside fold `TrainMean` `-0.70`).
  2. **Fixed Eshelby-Inspired Scaling Laws vs. Nested LOFO (`results/week3_master_summary.json`, `results/week3_xc_leverage_sensitivity.csv`, `fig2a`)**: Fitted via bounded 1D profile optimization (closed-form $a^*(c)$ scanned on $c \in [0, 10^4 \cdot \text{median}]$ + local Brent refinement), fixed size-only `Eshelby_Homologous_Size` achieves **LOFO $R^2 = 0.649$, MAE = `1.90 at.%`** on Track-1 ($N=27$; `core_vf_clean N=21`: `R² = 0.646`, MAE `1.95`); 3-law ensemble OOF achieves **MAE `1.79`, $R^2 = 0.682$, Q90 = `3.058 at.%`** (`core_vf_clean N=21`: MAE `1.79`, $R^2 = 0.694$, Q90 `2.56`). Nested LOFO is reported separately for **5 named physical ratios** (`0.602`), **20 ordered ratio pool** (`0.602`), and **full 98-law search** (`0.339`; `core_vf_clean`: `0.484`), alongside high-$M_s$ leverage sensitivity.
  3. **Tier-B Diagnostic Consistency (`fig2b`)**: One-parameter OLS $x_c = 0.60\,M_s^{\text{host}}/|dM_s/dx|$ (`All n=28 LOFO R² = 0.722` [noting Track-2 `XC_019` uses peak slope $|dM_p/dx|=21.16$; excluding `XC_019` gives `n=27 R² = 0.734`], Track-1 `n=25 R² = 0.579`) is strictly framed as a diagnostic consistency check using experimental slopes (per-series $q_i$ median `0.51`, IQR `0.39–0.76`, range `0.14–1.57`, `3/28` series with $q_i > 1$).
  4. **Host-Anchored Cross-Family LOFO Phase Ranking (`results/week3_lofo_rescue_comparison.csv`, `fig3a`)**: Using explicit `series_id` joins ($N=147$ cleaned Track-1, `0` off-line rows), fixed-threshold size-only Eshelby $\hat{\xi} \ge 1.0$ (no sample-label classification fit; scaling constants $(a, c)$ fitted strictly on training families' $x_c$) achieves **LOFO ROC-AUC = `0.874`** (`dx > 0` non-host: `0.835`), **Macro-F1 = `0.789`**, **BalAcc = `0.781`** — matching or exceeding the strict equal-input 3-feature `LogReg` trained on sample phase labels (`0.861` full / `0.840` non-host, Macro-F1 `0.753`), while outperforming `dx/Ms` (`0.829`), `Comp+Ms+dx` GBDT (`0.812`), `dx` alone (`0.788`), and composition-only RF (`0.556`).
- **Prospective Blind Lab DMA Pre-Registration v2.10 (`results/blind_dma_predictions.json`, `docs/BLIND_DMA_PROTOCOL.md`, `src/strainglassdb/blind_scoring.py`, `fig6`)**:
  - 4 series with 0 matches in our 157-source curated corpus and 0 hits in a 930-work OpenAlex `'strain glass'` query (`BLD_001` `Ti78-xNb22Mox`, `BLD_002` `Ti78-xNb22Fex`, `BLD_003` `Ti42Zr8Ni50-xFex`, `BLD_004` `Ni55-xCuxFe18Ga27`), **24 baseline ingots** (23 distinct melts + at most 1 pre-registered conditional bisecting ingot per series, max 4 portfolio-wide, on left-censoring), governed by the checksum-sealed executable reference implementation `src/strainglassdb/blind_scoring.py` (`evaluate_stage0_gate` & `score_blind_series`) with strict `x_5 > kappa * Ms + 3.058 + 0.30` gate, unified 6-decimal `kappa` & 3-decimal `Q90=3.058`/`RMSE=2.214`, hard per-series shift ceilings, and strict nested outer-fold coverage **`24/27`**, sealed with SHA-256 (`0172a7121badbda44f76b83e39a63dc9ee4634ec2ea25aa35c6a1345d59c2007`).

---

## 2. Quick Reproducibility & Integrity Checklist

Run from the unpacked bundle root (requires Python 3.11–3.12 with dependencies from `pyproject.toml`, e.g., `uv sync --python 3.12` or `pip install -e .`):

```bash
# 1. Verify SHA-256 manifest of every file in this review bundle
shasum -a 256 -c MANIFEST.sha256

# 2. Validate all 4 curated CSV tables (schema, Kelvin/at.% gates, VF Tg>T0, bidirectional FK integrity)
python scripts/03_validate_db.py
# Expected: valid: true, error_count: 0, warning_count: 2 (genuine cross-paper process spreads)

# 3. Verify cryptographic seal on prospective blind DMA v2.10 predictions (read-only safe)
python scripts/07_freeze_blind_predictions.py --verify
# Expected: PASS: SHA-256 seal verified (0172a7121badbda44f76b83e39a63dc9ee4634ec2ea25aa35c6a1345d59c2007)

# 4. Run full automated test suite
pytest -v
# Expected: 7 passed

# 5. (Optional full recompute) Regenerate features, LOSO/LOFO reports, and all Week-3 figures
python scripts/04_featurize.py
python scripts/05_train_loso.py --group-col alloy_system --track point_defect
python scripts/05_train_loso.py --group-col alloy_family --track point_defect
python scripts/06_week3_benchmark_and_figures.py
```

*(Note: `scripts/01_ingest_zotero.py` and `scripts/02_extract_pdf_text.py` are included for pipeline transparency only; copyrighted source PDFs and `data/interim/pdf_text/` are intentionally excluded from this review bundle.)*

---

## 3. Suggested Adversarial Audit Angles for Reviewing Agents

Please challenge this v2.10 bundle rigorously on the following eight dimensions:

1. **Curated Data Integrity & Provenance (`data/curated/*.csv`)**:
   - Inspect `samples.csv`, `systems_xc.csv`, `elastocaloric.csv`, and `sources.csv` for unit errors, duplicate specimens, secondary-citation attribution, bidirectional foreign-key consistency (`series_id`, `mt_sample_id`, `stg_sample_id`), conservative bracket-covering `xc_uncertainty_at_pct`, and `core_vf_clean` (`N=21`) endpoint definitions.
   - Audit the **2 remaining validator warnings** emitted by `scripts/03_validate_db.py` (`Ti48.7Ni51.3` ER vs DSC spread; `Ti68Zr18Nb11Sn3` air-cooled vs ice-WQ precipitation spread).
2. **Physical Constants & Feature Engineering (`src/strainglassdb/elements.py`, `featurize.py`)**:
   - Verify elemental properties, separation of `_HMIX_OXIDE_PROXIES` from Takeuchi–Inoue (2005) liquid metallic `_HMIX_PAIRS`, exclusion of `INTERSTITIAL_NONMETALS` (`B, C, N, O`) from metallic shear modulus proxy (`SMP_00402`), and parallel reporting of size-only `(0, 0)` vs weighted `defect_potency_proxy`.
3. **Zero-Leakage & 6-Tier Extrapolation Hygiene (`src/strainglassdb/loso.py`, `scripts/05_train_loso.py`, `06_week3_benchmark_and_figures.py`)**:
   - Audit all 6 non-strictly-nested holdout tiers (`Random 5-Fold`, `Formula-Grouped`, true `Leave-One-Source` LOGO, zero-overlap `LOSO`, `Leave-One-BaseSystem`, `LOFO`) plus fold `TrainMean` baselines, and confirm bounded 1D profile optimization (`_fit_ratio_profile`).
4. **Symbolic $x_c$ Scaling-Law Selection Bias & High-$M_s$ Leverage (`N=21` / `N=27` / `N=30`)**:
   - Compare fixed-formula LOFO against nested LOFO over (a) 5 named physical ratio formulas, (b) 20 ordered ratio candidates, and (c) full 98 symbolic candidates, alongside `results/week3_xc_leverage_sensitivity.csv`.
5. **Host-Anchored LOFO Phase-Boundary Ranking (`fig3a`)**:
   - Audit explicit `series_id` sample joining (`0` off-line rows), strict equal-input 3-feature `LogReg` on `(dx, host_Ms_over_Tm, eshelby_r_GPa)` alongside baseline controls (`dx/Ms`, `Comp+Ms+dx` GBDT, `dx` alone, composition-only RF), non-host (`dx > 0`) AUCs, and fixed-threshold confusion matrices.
6. **Tier-B Diagnostic Consistency (`fig2b`)**:
   - Verify Tier-B (`xc vs parent_Ms_K / |dMs/dx|`) is framed strictly as a diagnostic consistency check using experimental slopes, with per-series $q_i$ median, IQR, range, and $q_i > 1$ (`3/28`) counts reported.
7. **Prospective Blind DMA Pre-Registration v2.10 (`results/blind_dma_predictions.json`, `docs/BLIND_DMA_PROTOCOL.md`, `src/strainglassdb/blind_scoring.py`, `fig6`)**:
   - Verify SHA-256 seal (`--verify` in read-only / no-tmp sandbox), executable reference scorer `blind_scoring.py` (checksum-sealed in JSON; `evaluate_stage0_gate` & `score_blind_series`), strict `x_5 > kappa * Ms + 3.058 + 0.30` gate with hard per-series `max_preregistered_x6_at_pct` ceilings, locked $\ln\omega$ VF-vs-Arrhenius residual domain (`E_a > 0`), strict nested outer-fold coverage calibration (`24/27`), whole-interval high-side + right-censored falsifiability across all 4 six-ingot baseline grids, and byte-level JSON-to-Markdown sync.
8. **Visual & Statistical Consistency (`results/figures/fig1..fig6.png`)**:
   - Cross-check all 6 PNGs against `results/week3_master_summary.json`, `results/week3_leakage_ablation.csv`, `results/week3_lofo_rescue_comparison.csv`, `results/week3_ece_summary.csv`, and `results/blind_dma_predictions.json`.

---

## 4. Bundle Contents Overview

- `AUDIT_GUIDE.md` — This independent review guide
- `README.md` — Project overview & quick start
- `pyproject.toml`, `uv.lock` — Exact Python 3.12 dependency specification
- `MANIFEST.sha256` — Complete SHA-256 inventory of all files in this bundle
- `docs/` — `SCHEMA_AND_PROTOCOL.md`, `EXTRACTION_SOP.md`, `BLIND_DMA_PROTOCOL.md`
- `src/strainglassdb/` — `schema.py`, `elements.py`, `featurize.py`, `loso.py`, `blind_scoring.py`
- `scripts/` — Full pipeline scripts `01` through `08`
- `tests/test_pipeline.py` — Automated pytest suite (7 tests)
- `data/curated/` — 4 provenance-audited CSV tables (`sources`, `samples`, `systems_xc`, `elastocaloric`)
- `data/processed/` — Featurized ML matrices (`samples_features.csv`, `systems_xc_features.csv`)
- `data/raw/` — `external_supplement_shortlist.{csv,md}`, `gap_audit.md` (sanitized; no local paths)
- `results/` — LOSO/LOFO JSON reports, Week-3 benchmark CSVs, `blind_dma_predictions.json` + `.sha256`, and 6 publication-ready PNG figures (`results/figures/fig1..fig6.png`)
