# StrainGlassDB

**Provenance-Audited Experimental Database, Anti-Leakage Extrapolation Benchmark, and Eshelby-Inspired Scaling Laws for Metallic Strain Glass Alloys**

**English** | [简体中文](README.zh-CN.md) | [Full Manuscript (`npj` format)](paper/manuscript.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24755426.svg)](https://doi.org/10.5281/zenodo.24755426)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](https://www.python.org/downloads/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Release](https://img.shields.io/badge/version-v2.10-2ea44f.svg)](AUDIT_GUIDE.md)
[![Blind DMA Seal](https://img.shields.io/badge/Blind%20DMA-SHA--256%20Sealed-blue.svg)](docs/BLIND_DMA_PROTOCOL.md)

---

## Overview

**StrainGlassDB** is an open, strictly provenance-audited experimental database and reproducible machine-learning / symbolic scaling-law pipeline for **metallic ferroelastic strain glass (STG)** alloys. Every numeric entry in `data/curated/` is traced directly to its primary experimental publication (`doi`, page/figure pointer, and verbatim `evidence_quote`, with zero secondary citations) and enforced by automated physical-consistency and bidirectional foreign-key validation (`0 errors`).

Key contributions bundled in this repository:
1. **Four-Table Provenance-Audited Database (`data/curated/`)**:
   - **`sources.csv`**: **157 literature records / 156 unique DOIs** (`107 extracted`, `26 excluded_non_exp`, `10 excluded_out_of_scope`, `14 pending`).
   - **`samples.csv`**: **469 validated specimens** across **107 papers**, **9 alloy families**, and **50 unified chemical systems** (`320` Track-1 `point_defect`; `149` Track-2: `53 hybrid`, `50 nanoprecipitate`, `33 cold_work_dislocation`, `13 multicomponent_hea`), with explicit `series_id`, `stg_evidence_tier`, `Ms_branch`, and `Ms_scan_mode`.
   - **`systems_xc.csv`**: **30 critical-doping MT → STG series** across **6 alloy families** (`21` Track-1 `core_vf_clean` [noting `XC_007, XC_023, XC_024` use literature-anchored host *M*<sub>s</sub> and `XC_011, XC_012, XC_026` have `Crossover` lower endpoints retaining detectable MT], `27` Track-1 `point_defect`, `3` Track-2), with conservative bracket-covering radii and same-series sample foreign keys.
   - **`elastocaloric.csv`**: **55 elastocaloric & superelastic hysteresis records** across **26 papers**, stratified by loading mode (`tension`: 32, `compression`: 23).
2. **Six-Tier Extrapolation Ladder (`fig1`)**: Contrasts a non-grouped baseline (**Random 5-Fold**) against five strict non-nested group holdout axes (**Formula-Grouped**, **True Leave-One-Source [LOGO, zero DOI overlap]**, **LOSO [zero composition overlap]**, **Leave-One-BaseSystem**, and **LOFO [Family]**), showing how composition-only RF collapses from `0.902` ROC-AUC (`Random 5-Fold`) to **`0.439` (`LOFO`)** on `MT vs STG` and from `+0.53` to **`-0.45` (*R*<sup>2</sup>)** on Vogel–Fulcher *T*<sub>0</sub>.
3. **Compact Eshelby-Inspired Scaling Laws (`fig2`, `fig3`)**:
   - Using host *M*<sub>s</sub><sup>host</sup>/*T*<sub>m</sub><sup>host</sup> vs. local elastic stress scale *G*<sub>host</sub> · *δr* (requiring no experimental |d*M*<sub>s</sub>/d*x*| slope), fixed 2-parameter size-only `Eshelby_Homologous_Size` achieves **LOFO *R*<sup>2</sup> = `0.649`, MAE = `1.90 at.%`** on Track-1 (*N* = 27; `core_vf_clean` *N* = 21: *R*<sup>2</sup> = `0.646`, MAE `1.95`); the 3-law ensemble achieves **LOFO MAE = `1.79 at.%`, *R*<sup>2</sup> = `0.682`, Q90 = `3.058 at.%`** with **strict nested outer-fold coverage = `24/27` (88.9%)**, strongly outperforming black-box RF/GBDT LOFO (*R*<sup>2</sup> = `0.115–0.148`).
   - **Host-Anchored Cross-Family Phase Ranking (`N = 147` explicit `series_id` paths, `0` off-line rows)**: Fixed-threshold ξ̂ = Δ*x* / *x̂*<sub>c</sub> ≥ 1 (no sample phase-label classification fit) rescues LOFO `MT vs STG` ROC-AUC from **`0.556`** (composition-only RF) to **`0.874`** (`dx > 0` non-host: **`0.835`**, Macro-F1 **`0.789`**), matching or exceeding the strict equal-input 3-feature supervised `LogReg` (`0.861 / 0.840`, Macro-F1 `0.753`).
   - Full nested symbolic search selection bias (`5 named: 0.602` vs `20 ordered: 0.602` vs `98 full: 0.339`) and high-*M*<sub>s</sub> leverage sensitivity are transparently tabulated in `results/week3_xc_leverage_sensitivity.csv`.
4. **SHA-256 Pre-Registered Prospective Blind DMA Benchmark (`v2.10`, `fig6`)**:
   - 4 alloy series with 0 matches in our curated corpus (157 sources) and 0 hits in a 930-work OpenAlex `'strain glass'` query (`BLD_001` `Ti78-xNb22Mox`, `BLD_002` `Ti78-xNb22Fex`, `BLD_003` `Ti42Zr8Ni50-xFex`, `BLD_004` `Ni55-xCuxFe18Ga27`), **24 baseline ingots** (23 distinct melts + at most 1 pre-registered conditional bisecting ingot per series), governed by the checksum-sealed executable reference scorer `src/strainglassdb/blind_scoring.py` and sealed in `results/blind_dma_predictions.json` (SHA-256: `0172a7121badbda44f76b83e39a63dc9ee4634ec2ea25aa35c6a1345d59c2007`).

---

## Visual Summary

### 1. Six-Tier Extrapolation Ladder (Why Random CV Fails Across Alloy Families)
![Six-Tier Extrapolation Ladder](results/figures/fig1_leakage_ablation.png)

### 2. Universal Eshelby-Inspired *x*<sub>c</sub> Scaling & Tier-B Diagnostic Consistency
![Universal xc Scaling](results/figures/fig2_xc_universal_scaling.png)

### 3. Host-Anchored Cross-Family LOFO Phase Ranking & Out-of-Fold SHAP
![LOFO Phase Ranking and SHAP](results/figures/fig3_lofo_rescue_and_shap.png)

### 4. SHA-256 Pre-Registered Prospective Blind DMA Portfolio (`v2.10`)
![Pre-Registered Blind DMA Portfolio](results/figures/fig6_blind_dma_preregistration.png)

<details>
<summary><b>Click to view additional diagnostic figures (Fig. 4: T0 Family Diagnostics & Fig. 5: Mode-Stratified Elastocaloric Trade-offs)</b></summary>

#### Fig. 4 — Vogel–Fulcher *T*<sub>0</sub> Family Separation & Cross-Family Confounding Audit
![T0 Family Diagnostics](results/figures/fig4_t0_family_diagnostics.png)

#### Fig. 5 — Elastocaloric Operating Windows & Loading-Mode-Stratified Stress Hysteresis
![Elastocaloric Landscape](results/figures/fig5_elastocaloric_tradeoff.png)

</details>

---

## Repository Structure

```text
strain-glass-db/
├── README.md                    # Overview, visual summary & quick start
├── README.zh-CN.md              # Chinese homepage
├── paper/manuscript.md          # Complete technical manuscript formatted for npj Computational Materials
├── DATASHEET.md                 # Datasheet for Datasets (scope, provenance, known limitations)
├── AUDIT_GUIDE.md               # Independent reproducibility & adversarial audit checklist
├── CITATION.cff                 # Machine-readable citation metadata (GitHub / Zenodo)
├── LICENSE                      # Dual license: MIT (code) + CC BY 4.0 (curated datasets/docs)
├── .github/workflows/ci.yml     # Automated validation, SHA-256 seal, pytest & privacy CI
├── docs/
│   ├── SCHEMA_AND_PROTOCOL.md   # 4-table relational schema, physics rules & CV protocol
│   ├── EXTRACTION_SOP.md        # Primary-literature extraction & anti-hallucination SOP
│   └── BLIND_DMA_PROTOCOL.md    # Auto-synced pre-registered lab synthesis & DMA scoring SOP
├── data/
│   ├── curated/                 # Provenance-audited CSVs: sources, samples, systems_xc, elastocaloric
│   ├── processed/               # Featurized matrices (469 samples, 30 systems_xc; 100% H_mix coverage)
│   └── raw/                     # Literature gap audit & deduplicated supplement shortlist
├── src/strainglassdb/
│   ├── schema.py                # Pydantic v2 validators & metallurgical formula parser
│   ├── elements.py              # Elemental constants & Takeuchi–Inoue (2005) Miedema H_mix table
│   ├── featurize.py             # Composition, host-dopant & Eshelby stress-field descriptors
│   ├── loso.py                  # Leak-free group CV, zero-overlap guard, headless SHAP & bounded 1D profile laws
│   └── blind_scoring.py         # Checksum-sealed executable Stage-0 gate & blind DMA verdict scorer
├── scripts/
│   ├── 01_ingest_zotero.py      # Local Zotero snapshot & triage helper (pipeline transparency)
│   ├── 02_extract_pdf_text.py   # PyMuPDF page-indexed text helper (PDFs excluded for copyright)
│   ├── 03_validate_db.py        # Strict schema, physics, bidirectional FK & bracket-coverage gate
│   ├── 04_featurize.py          # Regenerate processed feature matrices from curated CSVs
│   ├── 05_train_loso.py         # Run LOSO/LOFO benchmarks, SHAP & symbolic scaling laws
│   ├── 06_week3_benchmark_and_figures.py  # 6-tier ladder, LOFO ranking, leverage & Figs 1–5
│   ├── 07_freeze_blind_predictions.py     # Generate/verify SHA-256 blind DMA seal & Fig 6
│   └── 08_build_review_bundle.py          # Build clean, privacy-audited release archive + MANIFEST
├── tests/
│   └── test_pipeline.py         # Automated pytest suite (7/7 PASS, read-only / no-tmp safe)
└── results/                     # Benchmark CSVs/JSONs, blind DMA seal & 6 publication PNGs
```

---

## Quick Start & Reproducibility

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/) (or standard `pip install -e .`):

```bash
# 1. Install locked Python 3.12 environment
uv sync --frozen --python 3.12

# 2. Validate curated database integrity (schema, Kelvin/at.% gates, VF Tg>T0, bidirectional FK & brackets)
uv run python scripts/03_validate_db.py
# Expected: valid: true, error_count: 0, warning_count: 2 (genuine cross-paper spreads)

# 3. Verify SHA-256 cryptographic seal on prospective blind DMA v2.10 predictions (read-only safe)
MPLCONFIGDIR=/nonexistent uv run python scripts/07_freeze_blind_predictions.py --verify
# Expected: PASS: SHA-256 seal verified (0172a7121badbda44f76b83e39a63dc9ee4634ec2ea25aa35c6a1345d59c2007)

# 4. Run automated test suite (7/7 PASS, including headless read-only/no-tmp sandbox)
MPLCONFIGDIR=/nonexistent uv run pytest -v --capture=sys -p no:cacheprovider

# 5. (Optional full recompute) Regenerate features, LOSO/LOFO benchmarks, and Figs 1–5
uv run python scripts/04_featurize.py
uv run python scripts/05_train_loso.py --group-col alloy_system --track point_defect
uv run python scripts/05_train_loso.py --group-col alloy_family --track point_defect
uv run python scripts/06_week3_benchmark_and_figures.py
```

---

## Using the Frozen Eshelby Scaling Law on a New Alloy

```python
import json
from strainglassdb.featurize import featurize_host_dopant

# Example: Predict critical Mo concentration x_c on a Beta-Ti host Ti78Nb22 (Ms_host = 340 K)
hd = featurize_host_dopant("Ti78Nb22", dopant_species="Mo", replaced_species="Ti")
params = json.loads(open("results/blind_dma_predictions.json").read())["frozen_model_parameters_track1_N27"]

ms_host = 340.0
preds = {}
for name, p in params.items():
    num = ms_host / hd["host_Tm_mean_K"] if p["num_col"] == "host_Ms_over_Tm" else ms_host
    den = hd["eshelby_r_GPa"] if p["den_col"] == "eshelby_r_GPa" else hd["eshelby_potency_GPa"]
    preds[name] = p["full_a"] * num / (den + p["full_c"])

xc_ens = sum(preds.values()) / len(preds)
print(f"Predicted x_c = {xc_ens:.2f} at.% (Empirical Q90 band: [{max(0.2, xc_ens-3.058):.2f}, {xc_ens+3.058:.2f}] at.%)")
```

---

## License & Citation

- **Code** (`src/`, `scripts/`, `tests/`): [MIT License](LICENSE)
- **Curated Experimental Datasets & Docs** (`data/`, `docs/`, `results/`): [CC BY 4.0](LICENSE)
- **Citation**: Please cite this repository via [`CITATION.cff`](CITATION.cff) ([DOI: 10.5281/zenodo.24755426](https://doi.org/10.5281/zenodo.24755426)) **and** cite the original primary experimental papers referenced via `doi` in `data/curated/sources.csv`. Literature discovery queries acknowledge [OpenAlex](https://help.openalex.org/).
