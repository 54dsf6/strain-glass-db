# StrainGlassDB Schema & Anti-Leakage Modeling Protocol (Direction A)

## 1. Scientific Scope & Core Deliverables

**Direction A** targets a high-impact, provenance-audited open database and interpretable machine-learning framework for **ferroelastic strain glass (STG) alloys**:

1. **StrainGlassDB (`data/curated/`)**: First open, strictly provenance-tracked experimental database spanning multiple alloy families (`Ti-Ni-X`, `Ti-Pd-X`, `Beta-Ti`, `Fe-Pd`, `Heusler`, `Cu-based`, `Au-Cu-Al`, etc.), anchored by the user's 136-paper Zotero core library (2005–2026) and supplemented with ~20–30 targeted papers in underrepresented families (`Cu-Al-Ni/Cu-Zn-Al`, `Fe-Pd`, `Heusler`) for balanced cross-system generalization.
2. **Stratified Defect Mechanism Modeling**: Explicitly separates **Track 1 (point-defect / compositional doping)** from **Track 2 (processing / nanoprecipitate / cold-work dislocation-induced)** strain glasses so compositional descriptors ($e/a$, $\delta$, $\Delta H_{\text{mix}}$) are never confounded by severe plastic deformation or precipitation states.
3. **Strict Anti-Leakage Validation**: All performance claims use **Leave-One-System-Out (LOSO)** and **Leave-One-Family-Out (LOFO)** group cross-validation—never random row splits.
4. **Interpretable Scaling Laws + Blind DMA Verification Interface**: Combines physics descriptors, SHAP attribution, and Pareto-optimal symbolic regression to distill compact scaling laws for critical defect concentration $x_c$ and freezing temperature $T_0/T_g$ (plus an elastocaloric window subset module), with pre-registered blind predictions ready for optional lab DMA verification.

---

## 2. Relational Table Schema (`data/curated/`)

All temperatures are stored in **Kelvin (K)**, compositions in **atomic percent (at.%)** summing to $100 \pm 0.5\text{ at.\%}$, stresses in **MPa**, strains in **%**, frequencies in **Hz**, and energies in **meV** (or **$\text{MJ/m}^3$** for hysteresis energy). Missing values are left empty (`""` / `NaN`), never imputed with `0`.

### 2.1 `sources.csv` (Paper-Level Provenance)
Primary key: `source_id` (e.g., `SRC_0001`).

| Column | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `source_id` | str | Yes | Unique ID (`SRC_0001`, ...) |
| `zotero_key` | str | No | 8-char Zotero item key (empty if external supplement) |
| `doi` | str | Yes | Canonical lowercase DOI (no `https://doi.org/` prefix) |
| `first_author` | str | Yes | First author surname |
| `year` | int | Yes | Publication year (1990–2030) |
| `journal` | str | No | Journal name |
| `title` | str | Yes | Paper title |
| `paper_type` | enum | Yes | `experimental`, `mixed`, `review`, `theory_sim` |
| `alloy_family_hint` | str | No | Primary alloy family tag |
| `source_origin` | enum | Yes | `zotero_core`, `supplement_cu`, `supplement_heusler`, `supplement_fepd`, `supplement_other`, `lab_dma` |
| `has_local_pdf` | bool | Yes | Whether full-text PDF is available locally |
| `extraction_status` | enum | Yes | `pending`, `extracted`, `verified`, `excluded_non_exp`, `excluded_out_of_scope` |
| `notes` | str | No | Exclusion reason or curation note |

### 2.2 `samples.csv` (Alloy & Processing-State Measurements)
Primary key: `sample_id` (e.g., `SMP_00001`). Foreign key: `source_id` + `doi`.

| Column | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `sample_id` | str | Yes | Unique sample/condition ID |
| `source_id` | str | Yes | Links to `sources.csv` |
| `doi` | str | Yes | Must match `sources.csv` |
| `alloy_family` | enum | Yes | Coarse LOSO/LOFO family: `Ti-Ni-X`, `Ti-Pd-X`, `Beta-Ti`, `Fe-Pd`, `Heusler-NiMnX`, `Heusler-NiFeGa`, `Heusler-CoNiGa`, `Cu-Al-X`, `Cu-Zn-X`, `Au-Cu-Al`, `Other-Metallic` |
| `alloy_system` | str | Yes | Specific chemical system, e.g., `Ti-Ni-Fe`, `Ti-Nb-O`, `Ni-Co-Mn-In`, `Cu-Al-Ni` (fine LOSO group key) |
| `base_system` | str | No | Undoped parent reference, e.g., `Ti50Ni50`, `Ti50Pd50`, `Fe70Pd30` |
| `formula_raw` | str | Yes | Parseable nominal atomic formula, e.g., `Ti50Ni44Fe6`, `Ti74Nb23Zr3` (sum $100 \pm 0.5$ at.%) |
| `dopant_element` | str | No | Primary dopant/excess element, e.g., `Fe`, `Ni_excess`, `O`, `Cr` |
| `dopant_at_pct` | float | No | Dopant or off-stoichiometry concentration $x$ (at.%) |
| `defect_mechanism` | enum | Yes | `point_defect`, `nanoprecipitate`, `cold_work_dislocation`, `grain_size`, `multicomponent_hea`, `hybrid` |
| `processing_state` | enum | Yes | `solution_treated`, `as_cast`, `aged`, `cold_rolled`, `annealed`, `single_crystal`, `other` |
| `anneal_temp_K` | float | No | Final heat-treatment temperature (K) |
| `anneal_time_h` | float | No | Final heat-treatment duration (hours) |
| `cold_work_pct` | float | No | Thickness/area reduction by cold rolling/drawing (%) |
| `parent_structure` | enum | No | `B2`, `BCC_beta`, `L21`, `FCC`, `DO3`, `other` |
| `martensite_structure` | enum | No | `B19p`, `B19`, `R`, `alpha_dp`, `FCT`, `2H_18R`, `L10`, `other` |
| `phase_state` | enum | Yes | `MT` (normal martensite), `Crossover` (STG+MT / STG-to-MT), `STG` (pure strain glass), `Parent` (untransformed austenitic/unfrozen), `Premartensite` |
| `Ms_K` | float | No | Martensitic start temperature (K); only for `MT` or `Crossover` with sharp transition |
| `Mf_K` | float | No | Martensitic finish temperature (K) |
| `As_K` | float | No | Austenite start temperature (K) |
| `Af_K` | float | No | Austenite finish temperature (K) |
| `T0_K` | float | No | Ideal Vogel-Fulcher freezing temperature $T_0$ (K) from $\omega = \omega_0 \exp[-E_a / k_B(T_g - T_0)]$ |
| `Tg_K` | float | No | Dynamic freezing peak/dip temperature $T_g(\omega)$ (K) |
| `Tg_freq_Hz` | float | No | Measurement frequency $\omega/2\pi$ (Hz) at which `Tg_K` is reported (typically 1 Hz) |
| `Ea_meV` | float | No | Vogel-Fulcher activation energy $E_a$ (meV) |
| `T_nd_K` | float | No | Nanodomain / precursor onset temperature $T_{\text{nd}}$ (K) |
| `method_T` | enum | Yes | Primary measurement technique: `DMA`, `DSC`, `XRD`, `Resistivity`, `TEM`, `SQUID`, `Mixed` |
| `evidence_location` | str | Yes | Exact pointer: e.g., `Table 1, p. 3` or `Fig. 2b (digitized), p. 4` |
| `evidence_quote` | str | Yes | Verbatim snippet (<=250 chars) or explicit figure-reading note confirming the numbers |
| `digitized_flag` | bool | Yes | `true` if extracted from a plot/phase diagram rather than text/table |
| `confidence` | enum | Yes | `high` (explicit text/table), `medium` (clear plot digitization), `low` (ambiguous/indirect) |
| `verified_by` | str | No | Reviewer initials / `double_checked` |
| `notes` | str | No | Additional context (e.g., B2->R->B19' two-step note) |

### 2.3 `systems_xc.csv` (Series-Level Critical Defect Concentration $x_c$ Table)
Primary key: `series_id` (e.g., `XC_001`). Captures each systematic composition series $A_{1-x}B_x$ crossing from `MT` to `STG`—the exact table needed for discovering the analytical $x_c(M_s^{(0)}, \delta, \Delta(e/a), \dots)$ scaling law.

| Column | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `series_id` | str | Yes | Unique series ID |
| `source_id` | str | Yes | Links to `sources.csv` |
| `doi` | str | Yes | Must match `sources.csv` |
| `alloy_family` | enum | Yes | Same enum as `samples.csv` |
| `alloy_system` | str | Yes | E.g., `Ti-Ni-Fe`, `Ti-Ni-Co`, `Ti-Pd-Cr`, `Fe-Pd` |
| `host_formula` | str | Yes | Undoped parent composition, e.g., `Ti50Ni50`, `Ti50Pd50` |
| `dopant_species` | str | Yes | Element symbol (e.g., `Fe`, `Co`, `Ni`, `Cr`, `Nb`, `O`) |
| `replaced_species` | str | No | Replaced host element (e.g., `Ni`, `Ti`, `Pd`), empty for interstitials (`O`, `N`) |
| `defect_mechanism` | enum | Yes | Normally `point_defect` for Track 1 scaling law |
| `parent_Ms_K` | float | Yes | Undoped host $M_s^{(0)}$ (K) |
| `xc_at_pct` | float | Yes | Critical dopant concentration $x_c$ (at.%) relative to `x_ref_at_pct` (midpoint of discrete bracket or author-drawn phase-diagram boundary within the closed bracket `[x_mt_max_at_pct, x_stg_min_at_pct]`) |
| `xc_uncertainty_at_pct` | float | Yes | Conservative covering radius (at.%): equals half-width `(x_stg_min - x_mt_max)/2` when `xc_at_pct` is the bracket midpoint, or `max(xc - x_mt_max, x_stg_min - xc)` when `xc_at_pct` adopts an author-stated boundary, guaranteeing `[xc - unc, xc + unc]` always covers `[x_mt_max_at_pct, x_stg_min_at_pct]` |
| `T0_at_xc_K` | float | No | Freezing temperature $T_0$ near $x_c$ (K) |
| `Tg_1Hz_at_xc_K` | float | No | $T_g(1\text{ Hz})$ near $x_c$ (K) |
| `dMs_dx_K_per_atpct` | float | No | Slope $|dM_s/dx|$ (K / at.%) in the martensitic regime |
| `processing_condition` | str | No | E.g., `solution treated 1273 K 1h WQ` |
| `evidence_location` | str | Yes | Exact pointer (`Fig. 5 phase diagram, p. 6`) |
| `evidence_quote` | str | Yes | Verbatim provenance quote |
| `confidence` | enum | Yes | `high`, `medium`, `low` |
| `notes` | str | No | Notes on composition definition (e.g., `x` in `Ti50Ni50-xFex` = `x` at.%) |
| `boundary_type` | enum | Yes | `mt_vanishing_to_vf_stg`, `mt_vanishing_no_vf`, `mt_vanishing_to_crossover`, or `prm_vanishing_to_vf_stg` |
| `x_ref_at_pct` | float | Yes | Baseline dopant concentration in `host_formula` (at.%) |
| `x_mt_max_at_pct` | float | Yes | Highest measured excess dopant concentration retaining detectable macroscopic MT (sample may be `MT` or `Crossover`) |
| `x_stg_min_at_pct` | float | Yes | Lowest measured excess dopant concentration at the upper boundary (`STG` or `Crossover` per `boundary_type`) |
| `host_ms_source` | enum | Yes | `same_paper_measured` or `literature_anchor` (e.g., `XC_007`, `XC_023`, `XC_024`) |
| `mt_sample_id` | str | No | Foreign key to `samples.csv` for `x_mt_max_at_pct` (empty only for literature-anchored host `XC_007`) |
| `stg_sample_id` | str | Yes | Foreign key to `samples.csv` for `x_stg_min_at_pct` (must be `STG` + `vf_confirmed` whenever `boundary_type == mt_vanishing_to_vf_stg`) |

### 2.4 `elastocaloric.csv` (Elastocaloric & Superelastic Hysteresis Subset)
Primary key: `ece_id` (e.g., `ECE_001`). Foreign key: `sample_id` + `source_id` + `doi`.

| Column | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `ece_id` | str | Yes | Unique record ID |
| `sample_id` | str | Yes | Must exist in `samples.csv` |
| `source_id` | str | Yes | Must exist in `sources.csv` |
| `doi` | str | Yes | Must match `sources.csv` |
| `test_mode` | enum | Yes | `compression`, `tension`, `bending`, `torsion` |
| `applied_strain_pct` | float | No | Maximum applied strain (%) |
| `applied_stress_MPa` | float | No | Maximum applied stress (MPa) |
| `strain_rate_s_inv` | float | No | Unloading/loading strain rate ($\text{s}^{-1}$) |
| `delta_T_ad_max_K` | float | No | Peak adiabatic temperature change $|\Delta T_{\text{ad}}|$ (K) |
| `T_test_min_K` | float | No | Lowest temperature tested with superelasticity/eCE (K) |
| `T_test_max_K` | float | No | Highest temperature tested with superelasticity/eCE (K) |
| `ece_window_width_K` | float | No | Reported operating temperature window $\Delta T_{\text{win}}$ (K) |
| `window_criterion` | str | No | Explicit criterion (e.g., `dT >= 5 K`, `>= 80% peak`, `superelastic recovery >= 90%`) |
| `hysteresis_stress_MPa` | float | No | Stress hysteresis $\Delta\sigma$ (MPa) |
| `hysteresis_energy_MJ_m3` | float | No | Dissipated loop area ($\text{MJ/m}^3$) |
| `recoverable_strain_pct` | float | No | Recoverable superelastic strain (%) |
| `evidence_location` | str | Yes | Exact pointer |
| `evidence_quote` | str | Yes | Verbatim provenance quote |
| `confidence` | enum | Yes | `high`, `medium`, `low` |
| `notes` | str | No | Notes |

---

## 3. Physical Sanity & Validation Rules (`scripts/03_validate_db.py`)

Every commit to `data/curated/*.csv` must pass:
1. **Referential integrity**: Every `source_id` and `doi` in `samples.csv`, `systems_xc.csv`, `elastocaloric.csv` matches `sources.csv`; every `sample_id` in `elastocaloric.csv` exists in `samples.csv`.
2. **Formula mass balance**: Parsed `formula_raw` sums to $100.0 \pm 0.5\text{ at.\%}$ (except explicitly flagged interstitial/trace-doped notations converted to exact normalized atomic fractions).
3. **Thermodynamic ordering**:
   - When both `T0_K` and `Tg_K` are present: $T_g(\omega) > T_0$ and $0 < T_g - T_0 < 150\text{ K}$.
   - When both `Ms_K` and `Mf_K` are present: $M_s \ge M_f$.
   - When both `Af_K` and `As_K` are present: $A_f \ge A_s$.
   - Physical bounds: $10\text{ K} \le T \le 1200\text{ K}$; $0 < x_c \le 50\text{ at.\%}$.
4. **Provenance completeness**: `doi`, `evidence_location`, and `evidence_quote` are strictly non-empty on all curated rows.
5. **Duplicate & conflict detection**: Flags identical `(formula_raw, processing_state, anneal_temp_K, cold_work_pct)` entries across papers when $T_0$ or $M_s$ disagrees by $> 25\text{ K}$ for manual adjudication.

---

## 4. Anti-Leakage Cross-Validation & Modeling Protocol

1. **Two Mandatory Group-CV Levels**:
   - **Fine LOSO (`group = alloy_system`)**: Holds out an entire chemical system (e.g., all `Ti-Ni-Fe` compositions) while training on other systems (`Ti-Ni-Co`, `Ti-Ni-Cr`, `Ti-Pd-Cr`, `Ti-Nb-O`, ...). Measures ternary/dopant extrapolation.
   - **Coarse LOFO (`group = alloy_family`)**: Holds out an entire alloy family (e.g., all `Fe-Pd` or all `Heusler-NiMnX` or all `Cu-Al-X`) while training on the other families. Measures true cross-family universality.
2. **Zero Leakage Inside Folds**:
   - Standardization, median imputation of optional descriptors, feature selection, and hyperparameter tuning MUST occur strictly inside each training fold (`sklearn.pipeline.Pipeline` + nested inner `GroupKFold`).
   - Papers reporting multiple measurements of the same alloy series always stay in the same group fold.
3. **Two Modeling Tracks**:
   - **Track 1 (Primary Physics Scaling Law)**: `defect_mechanism == "point_defect"` only, using compositional + host-dopant descriptors (`e/a`, `delta_r`, `delta_chi`, `delta_G`, `H_mix`, `S_mix`, `dopant_r_mismatch`, `dopant_ea_diff`, `parent_Ms_K`).
   - **Track 2 (Full Practical Phase/Window Model)**: All mechanisms, adding processing/microstructure indicators (`defect_mechanism`, `cold_work_pct`, `anneal_temp_K`).
4. **Baselines & Interpretability**:
   - Always report naive baseline (group-mean / linear in $e/a$ alone) alongside Ridge, Random Forest, XGBoost, and symbolic Pareto laws.
   - Compute SHAP values on out-of-fold models to verify physical monotonicity (e.g., higher defect mismatch $\delta$ or $|dM_s/dx|$ lowers $x_c$ and depresses $T_0$).
5. **Optional Lab DMA Blind Test**:
   - Freeze model weights + SHA-256 hash of blind predictions (`results/blind_dma_predictions.json`) **before** melting/testing any new alloy on DMA, then append experimental results with `source_origin = lab_dma`.
