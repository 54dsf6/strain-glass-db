# Datasheet for StrainGlassDB (`v2.10`)

Following Gebru et al., *Datasheets for Datasets* (*Commun. ACM* 2021).

---

## 1. Motivation

- **Purpose**: Provide an open, strictly provenance-audited, relational experimental database of **metallic ferroelastic strain glass (STG)** alloys to (i) quantify data-leakage inflation in small-sample alloy machine learning, (ii) establish compact, physically interpretable scaling laws for critical defect concentration $x_c$ across alloy families, and (iii) support transparent, pre-registered prospective experimental validation.
- **Scope Boundary**: **Metallic ferroelastic alloys only** (`Ti-Ni-X`, `Ti-Pd-X`, `Heusler-NiMnX`, `Heusler-NiFeGa`, `Fe-Pd`, `Beta-Ti`, `Au-Cu-Al`, `Cu-Al-X`, `Other-Metallic`). Non-metallic oxides, relaxor ferroelectrics, polymers, spin-glass-only systems, and purely computational/DFT/phase-field papers are explicitly excluded and logged in `data/curated/sources.csv`.

---

## 2. Composition & Relational Structure

Four curated, schema-validated CSV tables live in `data/curated/` (all validated with `scripts/03_validate_db.py`, `0 errors`):

| Table | Rows | Primary Key | Contents |
| :--- | :---: | :--- | :--- |
| `sources.csv` | **157** (156 unique DOIs) | `source_id` | Full literature audit trail (`107 extracted`, `26 excluded_non_exp`, `10 excluded_out_of_scope`, `14 pending` without accessible local PDF; `SRC_0001` documented duplicate DOI of `SRC_0135`). |
| `samples.csv` | **469** | `sample_id` | Individual experimental specimens across 107 papers, 9 families, 50 unified chemical systems (`320` Track-1 `point_defect`; `149` Track-2: `53 hybrid`, `50 nanoprecipitate`, `33 cold_work_dislocation`, `13 multicomponent_hea`), with `series_id`, `stg_evidence_tier`, `Ms_branch`, and `Ms_scan_mode`. |
| `systems_xc.csv` | **30** | `series_id` | Systematic MT $\to$ STG doping series across 6 alloy families (`21` Track-1 `core_vf_clean`, `27` Track-1 `point_defect`, `3` Track-2), with `boundary_type`, `x_ref_at_pct`, discrete bracket `[x_mt_max_at_pct, x_stg_min_at_pct]`, conservative covering radius `xc_uncertainty_at_pct`, `host_ms_source`, and same-series endpoint foreign keys (`mt_sample_id`, `stg_sample_id`). |
| `elastocaloric.csv` | **55** | `ece_id` | Linked elastocaloric & superelastic hysteresis records across 26 independent papers, explicitly stratified by `test_mode` (`tension`: 32, `compression`: 23). |

---

## 3. Collection, Extraction & Anti-Hallucination Provenance

- **Zero Secondary Citations**: Every numeric value is traced directly to its primary experimental publication (`doi`, `evidence_location`, and verbatim `evidence_quote`). Where a primary paper itself cites an external host $M_s$ (`XC_007`, `XC_023`, `XC_024`), `host_ms_source` is explicitly labeled `literature_anchor`.
- **Unit & Physical Gates**:
  - All temperatures normalized to Kelvin ($T[\text{K}] = T[^\circ\text{C}] + 273.15$, bounded $[10, 1200]\text{ K}$).
  - All compositions parsed and verified to $100.0 \pm 0.5\text{ at.\%}$.
  - Strict physical separation of Vogel–Fulcher ideal freezing temperature `T0_K` and AC dynamic freezing temperature `Tg_K` (`Tg_freq_Hz` mandatory whenever `Tg_K` is present; $0 < T_g - T_0 < 150\text{ K}$).
  - Non-metallic interstitials (`B, C, N, O`) are excluded from metallic shear/bulk modulus averages; oxide mixing-enthalpy proxies (`_HMIX_OXIDE_PROXIES`, affecting `SMP_00185` and `SMP_00229`) are strictly segregated from Takeuchi & Inoue (2005) liquid metallic pairs (`_HMIX_PAIRS`).
- **Conflict Transparency**: `scripts/03_validate_db.py` emits exactly 2 non-blocking warnings representing genuine cross-paper measurement/processing spreads (`Ti48.7Ni51.3` ER vs DSC $M_s$; `Ti68Zr18Nb11Sn3` air-cooled vs ice-WQ $T_0$).

---

## 4. Known Limitations & Recommended Scope of Use

1. **Small-$N$ High-$M_s$ Leverage in `systems_xc.csv`**: Track-1 contains $N = 27$ series across 6 families (`21` `core_vf_clean`). Three `Ti-Pd-X` series ($M_s^{\text{host}} = 810\text{ K}$) exert substantial range leverage on pooled $R^2$ (removing them preserves MAE at `1.85 at.%` while range compression reduces $R^2$ from `0.649` to `0.403`). Full sensitivity tables are provided in `results/week3_xc_leverage_sensitivity.csv`.
2. **Cross-Family $T_0$ Non-Extrapolability**: Composition-only ML cannot reliably extrapolate Vogel–Fulcher $T_0$ to unseen alloy families (LOFO $R^2 = -0.45$, MAE `57.1 K`); the pooled `T0(xc)` vs. host electronegativity correlation ($r = +0.529$) is largely family-driven (within-family de-meaned $r = +0.205$).
3. **Track-2 Microstructural & Process Sensitivity**: Cold-worked (`cold_work_dislocation`) and nanoprecipitate-driven (`nanoprecipitate`/`hybrid`) STG transitions depend strongly on dislocation density, precipitate size/coherency, and cooling rate, which are not captured by bulk composition alone.
4. **Loading-Mode Confounding in `elastocaloric.csv`**: Stress hysteresis must always be analyzed stratified by `test_mode` (compression vs. tension); `ECE_055` (`1140 MPa`) is an FIB single-crystal micropillar compression specimen, not a bulk polycrystal.

---

## 5. Copyright, Privacy & Maintenance

- **No Copyrighted PDFs**: Original publisher PDFs and full-text PDF dumps (`data/interim/`) are strictly excluded from this repository. Only factual experimental measurements, metadata, DOIs, and short verbatim provenance quotes are redistributed.
- **Privacy Clean**: Zero local filesystem paths, personal identifiers, or unpublished proprietary laboratory measurements are included.
- **Reproducibility & CI**: Every commit is automatically validated via `.github/workflows/ci.yml` (`03_validate_db.py`, `07_freeze_blind_predictions.py --verify`, and `pytest -v`).
