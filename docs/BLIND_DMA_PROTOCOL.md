# StrainGlassDB — Pre-Registered Prospective Blind DMA Validation Protocol (v2.10)

> **Status**: Cryptographically frozen BEFORE alloy synthesis and testing (`2026-12-02T13:15:11Z`)  
> **Frozen Predictions**: `results/blind_dma_predictions.json`  
> **SHA-256 Seal**: `0172a7121badbda44f76b83e39a63dc9ee4634ec2ea25aa35c6a1345d59c2007` (`results/blind_dma_predictions.sha256`)  
> **Authoritative Executable Scorer**: `src/strainglassdb/blind_scoring.py` (`evaluate_stage0_gate` & `score_blind_series`, checksum-sealed in frozen JSON)  
> **Verification Command**: `.venv/bin/python scripts/07_freeze_blind_predictions.py --verify` (read-only safe, zero Matplotlib dependency)

---

## 1. Scientific Purpose & Pre-Registration Safeguards (v2.10)

1. **Continuous Solid-Solution Design**: Pairs 100% continuous BCC-soluble **`Ti78-xNb22Mox`** (`BLD_001`) with **`Ti78-xNb22Fex`** (`BLD_002`) on an identical `Ti78Nb22` host ingot to test a **zero-shot unseen alloy family (`Beta-Ti`, 0 series in `systems_xc.csv`)** while isolating the Mo vs Fe Eshelby size/potency contrast; complements them with elevated-$M_s$ non-precious **`Ti42Zr8Ni50-xFex`** (`BLD_003`) and sparse ferromagnetic Heusler **`Ni55-xCuxFe18Ga27`** (`BLD_004`).
2. **Mandatory Stage-0 Host Go/No-Go & Strict Composition-Margin Gate**: Before melting doped ingots, each `x = 0` host (`Ti78Nb22`, `Ti42Zr8Ni50`, `Ni55Fe18Ga27`) MUST pass DSC + RT XRD + EDS confirmation: (i) measurable first-order $M_s^{\text{host,exp}}$, (ii) complete reverse reset $A_f^{\text{host,exp}} \le 440\text{ K}$ inside the 450 K DMA ceiling, (iii) verified single-phase matrix (secondary phase $< 5\text{ vol.\%}$, plus O $< 0.2\text{ at.\%}$ and fixed $< 24\text{ h}$ quench-to-DMA wait time for `Ti78Nb22` $\omega$ control), and (iv) **strict pre-melting conditional falsifiability inequality with explicit $\pm 0.30\text{ at.\%}$ EDS tolerance margin**:
   $$x_5 > \kappa M_s^{\text{host,exp}} + Q_{90} + 0.30$$
   evaluated **strictly using the identical 6-decimal `conditional_Ms_sensitivity_at_pct_per_K` ($\kappa$, displayed verbatim to 6 decimals in Section 2) and 3-decimal `falsification_tol_at_pct` ($Q_{90} = 3.058\text{ at.\%}$)** across nominal checks, Stage-0 gating, and final unblinded scoring. Using the strict inequality (`>`) guarantees that even at the exact worst-case permissible $-0.30\text{ at.\%}$ EDS deviation, $x_{5,\text{meas}} \ge x_5 - 0.30 > U$ remains strictly outside the Q90 band. If upward host-$M_s$ drift causes $x_5 \le U + 0.30$ (where $U = \kappa M_s^{\text{host,exp}} + 3.058$), deterministically shift $[x_5, x_6]$ prior to melting to $[x_5^{\text{new}}, x_6^{\text{new}}] = [\lceil(U + 0.50)\rceil_{0.5},\ \lceil(U + 0.50)\rceil_{0.5} + 3.0]$ **if and only if** $x_6^{\text{new}} \le x_{6,\max}^{\text{sol}}$ (hard per-series pre-registered ceilings stored in JSON: `BLD_001: 15.0`, `BLD_002: 12.0`, `BLD_003: 14.0`, `BLD_004: 14.0 at.%`). If $x_6^{\text{new}} > x_{6,\max}^{\text{sol}}$, the series is **deterministically flagged `Host_Stage0_GridInsufficient`** prior to melting doped ingots (zero researcher degrees of freedom). Any host failing (i)–(iii) is flagged `Host_Stage0_OutOfDomain`.
3. **Whole-Interval Falsifiability Guaranteed on Every Series**: Every 6-ingot baseline grid (**4 series × 6 baseline ingots = 24 baseline ingots**, or **23 distinct arc-melted ingots** sharing the `Ti78Nb22` host; plus at most **1 pre-registered conditional bisecting ingot** at $x_1/2$ per series, up to 4 across the portfolio, only if left-censoring occurs without low-side falsification) satisfies $x_5 > \kappa M_s^{\text{host,nom}} + 3.058 + 0.30$, guaranteeing unambiguous high-side **Bracketed Falsification** and **Right-Censored Falsification**. (`BLD_001`, `BLD_003`, and `BLD_004` are also low-side whole-interval falsifiable; for `BLD_002`, because $\hat{x}_c - Q_{90} \approx 0.27\text{ at.\%}$ approaches zero, left-censoring at $x_1=1.0$ triggers the single pre-registered $0.5\text{ at.\%}$ bisecting ingot while high-side and right-censoring remain strictly falsifiable.)
4. **Strictly Nested Outer-Fold Empirical Calibration**: On Track-1 ($N=27$), the 3-law ensemble LOFO OOF achieves MAE = **`1.793` at.%**, RMSE = **`2.214` at.%**, empirical Q90 = **`3.058` at.%**, with **strictly nested outer-fold coverage = `24/27` (88.9%)** (inner LOFO Q90 re-fit strictly inside each outer training set with zero outer-family leakage). For the unseen `Beta-Ti` family, this band is labeled an **empirical cross-family error band** (and `T0` prior windows draw on the 9 curated `Beta-Ti` samples in `samples.csv`, whereas `x_c` training uses 0 `Beta-Ti` series).
5. **Auto-synced from frozen JSON**: Every number in Section 2 below is generated directly from `results/blind_dma_predictions.json`.

---

## 2. Frozen Blind Portfolio v2.10 (4 Series, 24 Baseline Ingots / 23 Distinct Melts)

| Blind ID | Series | Family | Nominal $M_s^{\text{host}}$ | Ensemble $\hat{x}_c$ (at.%) | Empirical Q90 Band | $\kappa$ (at.%/K) | Expected $T_0$ Window | 6-Ingot Baseline Grid ($x$, at.%) & Top Falsifiable Interval |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`BLD_001`** | `Ti78-xNb22Mox` | `Beta-Ti` | 340 K | **4.92** (disp. ±0.78) | `[1.86, 7.98]` | `0.014464` | `126–255 K` | `0, 1.5, 3.5, 5.5, 8.5, 11` (top int. `[8.5,11]` > `7.98`) |
| **`BLD_002`** | `Ti78-xNb22Fex` | `Beta-Ti` | 340 K | **3.33** (disp. ±0.40) | `[0.27, 6.39]` | `0.009801` | `126–255 K` | `0, 1, 2.5, 4, 7, 9.5` (top int. `[7,9.5]` > `6.39`) |
| **`BLD_003`** | `Ti42Zr8Ni50-xFex` | `Ti-Ni-X` | 375 K | **6.55** (disp. ±0.60) | `[3.49, 9.60]` | `0.017456` | `120–202 K` | `0, 2.5, 5, 7.5, 11, 14` (top int. `[11,14]` > `9.60`) |
| **`BLD_004`** | `Ni55-xCuxFe18Ga27` | `Heusler-NiFeGa` | 285 K | **6.74** (disp. ±0.71) | `[3.68, 9.80]` | `0.023657` | `228–327 K` | `0, 2.5, 5, 7.5, 11, 14` (top int. `[11,14]` > `9.80`) |

> **Priority Minimal 2-Series Lab Pair**: **`BLD_001` (`Ti78-xNb22Mox`) + `BLD_002` (`Ti78-xNb22Fex`)** (11 distinct arc-melted ingots sharing `Ti78Nb22`) — tests a completely unseen alloy family (`Beta-Ti`, 0 series in `systems_xc.csv`) AND isolates the Mo vs Fe Eshelby size/potency ratio on an identical `Ti78Nb22` host ingot.

---

## 3. Experimental Synthesis, Blind Coding & DMA SOP

1. **Random Blind Sample IDs**: Before DSC/DMA testing, assign randomized blind specimen IDs so the operator fitting $T_g(\omega)$ and $T_0$ is blinded to nominal $x$ and predicted phase state.
2. **Arc Melting & Heat Treatment**:
   - Arc-melt $\ge 99.95\text{ wt.\%}$ charges under Ti-gettered Ar (4–5 remelts, mass loss $< 0.3\text{ wt.\%}$); wrap `Beta-Ti` and `Ti-Zr-Ni` ingots in Ta foil inside Ar-backfilled quartz ampoules.
   - `BLD_001` & `BLD_002` (`Beta-Ti`): Homogenize 1273 K / 6 h -> ice-WQ; fix quench-to-DMA elapsed time ($< 24\text{ h}$) and keep cold-rolling/oxygen protocol identical across all ingots.
   - `BLD_003` (`Ti-Zr-Ni-Fe`): Homogenize 1273 K / 24 h -> ST 1273 K / 1 h -> ice-WQ.
   - `BLD_004` (`Ni-Cu-Fe-Ga`): Anneal 1273 K / 24 h -> ice-WQ across all 6 ingots (must re-anchor to ice-WQ `x=0` host $M_s^{\text{host,exp}}$).
3. **Mandatory Phase-Purity & Measured-Composition Gate**:
   - **RT XRD** (allowing expected thermal martensite at low $x$) + **SEM/EDS** on every ingot: confirm matrix composition within $\pm 0.30\text{ at.\%}$ of nominal and secondary precipitate fraction $< 5\text{ vol.\%}$. All unblinded interval evaluations strictly use the **EDS-measured matrix dopant concentration $x_{i,\text{meas}}$** for every qualified single-phase ingot (recording any $> 0.30\text{ at.\%}$ drift explicitly). Ingots with secondary phase $\ge 5\text{ vol.\%}$ or severe matrix depletion are classified **Out-of-Domain (Track-2)** prior to unblinding.
4. **DSC & Cryogenic LN$_2$ DMA**:
   - **DSC**: Cooling/heating at 10 K/min from `450 K` down to `120 K` (extract $M_s, M_f, A_s, A_f, \Delta H$).
   - **DMA**: Single-cantilever/3-point bending, cooling sweep **`450 K -> 100 K`** at **2 K/min** across 7 frequencies **`0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0 Hz`**; repeat one check scan to verify reproducibility.
   - **Vogel–Fulcher Confirmation (Locked Residual Domain)**: Fit storage-modulus dip $T_g(\omega)$ to $\omega = \omega_0 \exp[-E_a / (k_B (T_g - T_0))]$ vs. linear Arrhenius ($T_0 \equiv 0$) on the **same $\ln\omega$ residual domain** across all 7 measured frequencies ($n = 7$); require $E_a > 0$, $R^2_{\ln\omega} \ge 0.98$, strictly lower $\text{RMSE}_{\ln\omega}$ and strictly lower $\text{AIC} = n\ln(\text{RSS}/n) + 2k$ ($k_{\text{VF}}=3$ vs. $k_{\text{Arr}}=2$) than Arrhenius, $\Delta T_g(0.2 \to 20\text{ Hz}) \ge 3.0\text{ K}$, $1 < T_g(1\text{ Hz}) - T_0 < 150\text{ K}$, and DSC $\Delta H < 1.5\text{ J/g}$.

---

## 4. Pre-Registered Exhaustive & Mutually Exclusive Evaluation Criteria

All evaluations are executed verbatim by the checksum-sealed reference implementation **`src/strainglassdb/blind_scoring.py`** (`evaluate_stage0_gate` and `score_blind_series`) using the **zero-free-parameter conditional prediction** $\hat{x}_c^{\text{cond}} = \kappa \cdot M_s^{\text{host,exp}}$ (frozen JSON 6-decimal $\kappa$), **EDS-measured matrix compositions $x_{i,\text{meas}}$**, and **3-decimal tolerances** ($\text{RMSE} = 2.214\text{ at.\%}$, $Q_{90} = 3.058\text{ at.\%}$), while also reporting raw nominal error.

### 4.1 Qualified Doped-Ingot Domain & Three-State Classification
Let $S_{\text{doped}} = \{(x_{(1)}, s_{(1)}), \dots, (x_{(m)}, s_{(m)})\}$ be **all doped ingots ($x > 0$ ONLY; the `x = 0` host ingot is used exclusively for Stage-0 anchoring and is NEVER used as a primary crossing lower bound)** that pass the Section 3 single-phase & composition gate (secondary phase $< 5\text{ vol.\%}$, no severe matrix depletion) and complete both Section 3.4 scans — **DSC (`450 -> 120 K`) and DMA (`450 -> 100 K`)** — ordered strictly by increasing EDS-measured matrix dopant concentration $x_{(1)} < x_{(2)} < \dots < x_{(m)}$. **No active-signal precondition is used to exclude flat scans**: every qualified doped ingot is exhaustively classified into exactly one of three states:
- **`VF_STG`**: Macroscopic first-order MT completely suppressed (DSC $\Delta H < 1.5\text{ J/g}$, no MT peak) AND all Section 3.4 Vogel–Fulcher criteria satisfied ($E_a > 0$, $R^2_{\ln\omega} \ge 0.98$, VF strictly beats Arrhenius in $\text{RMSE}_{\ln\omega}$ and AIC on the 7-point $\ln\omega$ domain, $\Delta T_g \ge 3.0\text{ K}$, $1 < T_g(1\text{ Hz}) - T_0 < 150\text{ K}$).
- **`MacroMT`**: Detectable macroscopic first-order MT remains present (covering both pure `MT` and `Crossover` ingots that still exhibit a first-order MT peak/step, matching `x_mt_max_at_pct` in `systems_xc.csv`).
- **`Non_VF_NoMT`**: Macroscopic MT absent AND Section 3.4 VF-STG criteria not satisfied (covering a flat non-transforming parent phase, freezing below the `100 K` scan limit, or a non-VF dispersive anomaly).

**Strict Lowest-$x$ `VF_STG` Binding & Rule Precedence**: Rules 1 and 2 ALWAYS take strict precedence over Rules 3–6. Any primary crossing is bound strictly to the **lowest-$x$ (first) `VF_STG` ingot** at index $j^*$: if $j^* = 1$ (lowest doped ingot is `VF_STG`), the series enters Rule 2 exclusively regardless of any higher-$x$ MT re-entry or oscillation; if $j^* \ge 2$, any higher-$x$ non-monotonic MT re-entry at indices $> j^*$ is ignored.

### 4.2 Complete Mutually Exclusive Decision Tree (`score_blind_series`)
Every series maps deterministically to **exactly one** final verdict in strict sequential order:

1. **Rule 1 (`Out_of_Domain` — Pre-Condition & Structural Validity)**: Triggered immediately — **before computing $\hat{x}_c^{\text{cond}}$** (`xc_cond = None`) — if (a) the `x = 0` host fails Stage-0 (`Host_Stage0_OutOfDomain` or `Host_Stage0_GridInsufficient`) or $M_s^{\text{host,exp}}$ is missing/non-finite; OR (after verified host $M_s$) if (b) $m = 0$ (no qualified single-phase doped ingots), OR (c) two qualified doped ingots share an identical measured composition with conflicting states (or an invalid $x_{\text{meas}} \le 0$).
2. **Rule 2 (`Left_Censored_Branch` — Lowest Qualified Doped Ingot $s_{(1)} = \text{VF\_STG}$)**:
   - If $x_{(1)} < \hat{x}_c^{\text{cond}} - 3.058$ -> **`Left_Censored_Falsification`** (unambiguous overprediction).
   - Otherwise, synthesize the single pre-registered conditional bisecting ingot at nominal $x_1 / 2$ (until that bisecting ingot is tested, `score_blind_series()` returns the explicit non-terminal intermediate status **`Awaiting_Bisection_Ingot`**):
     - If the bisecting ingot fails Section 3 single-phase purity, yields `Non_VF_NoMT`, or has invalid/inverted $x_{1/2,\text{meas}} \le 0$ or $x_{1/2,\text{meas}} \ge x_{(1)}$ -> **`Out_of_Domain`**.
     - If the bisecting ingot is `VF_STG` with $x_{1/2,\text{meas}} < \hat{x}_c^{\text{cond}} - 3.058$ -> **`Left_Censored_Falsification`**.
     - If the bisecting ingot is `VF_STG` with $x_{1/2,\text{meas}} \ge \hat{x}_c^{\text{cond}} - 3.058$ -> terminal verdict **`Left_Censored_UnderResolved`** (no further ingots added, never counted as confirmation).
     - If the bisecting ingot is `MacroMT` with strictly ordered $0 < x_{1/2,\text{meas}} < x_{(1)}$ -> forms the primary doped crossing bracket $[x_{\text{lo}}, x_{\text{hi}}] = [x_{1/2,\text{meas}}, x_{(1)}]$ and proceeds to **Rules 3–5**.
3. **Rules 3–5 (Primary Crossing Bound to Lowest-$x$ `VF_STG` at Index $j^* \ge 2$)**: If `VF_STG` exists in $S_{\text{doped}}$ (with $s_{(1)} \ne \text{VF\_STG}$), let $j^* \ge 2$ be the smallest index with $s_{(j^*)} = \text{VF\_STG}$:
   - If the **immediately preceding** ingot $s_{(j^*-1)} = \text{Non\_VF\_NoMT}$ -> **`Out_of_Domain`** (primary boundary blocked; non-adjacent `Non_VF_NoMT` at indices $< j^*-1$ does not block a valid adjacent `MacroMT` $\to$ `VF_STG` bracket).
   - Otherwise ($s_{(j^*-1)} = \text{MacroMT}$), set $[x_{\text{lo}}, x_{\text{hi}}] = [x_{(j^*-1)}, x_{(j^*)}]$:
     - **Rule 3 (`Strong_Confirmation`)**: $[x_{\text{lo}}, x_{\text{hi}}]$ overlaps $[\hat{x}_c^{\text{cond}} - 2.214,\ \hat{x}_c^{\text{cond}} + 2.214]$ at.% (1× ensemble LOFO RMSE).
     - **Rule 4 (`Consistent`)**: Does NOT meet Rule 3 AND overlaps $[\hat{x}_c^{\text{cond}} - 3.058,\ \hat{x}_c^{\text{cond}} + 3.058]$ at.% (calibrated ensemble LOFO Q90).
     - **Rule 5 (`Bracketed_Falsification`)**: Lies strictly outside $\hat{x}_c^{\text{cond}} \pm 3.058$ at.% ($x_{\text{hi}} < \hat{x}_c^{\text{cond}} - 3.058$ or $x_{\text{lo}} > \hat{x}_c^{\text{cond}} + 3.058$).
4. **Rule 6 (`Right_Censored_Falsification` vs. `Out_of_Domain` — Zero `VF_STG` Anywhere in $S_{\text{doped}}$)**:
   - If ANY qualified doped ingot is `Non_VF_NoMT` -> **`Out_of_Domain`**.
   - Otherwise (every qualified doped ingot is `MacroMT`): if highest qualified $x_{(m)} > \hat{x}_c^{\text{cond}} + 3.058$ -> **`Right_Censored_Falsification`**; else ($x_{(m)} \le \hat{x}_c^{\text{cond}} + 3.058$) -> **`Out_of_Domain`** (never counted as confirmation).
