# StrainGlassDB Literature Extraction SOP

## 1. Workflow Overview

1. **Ingest & Triage (`scripts/01_ingest_zotero.py`)**
   - Generates `data/raw/zotero_catalog.csv`, `data/raw/extraction_queue.json`, `data/raw/gap_audit.md`, and initializes `data/curated/sources.csv`.
   - Papers are automatically assigned to 4 tiers:
     - **Tier 1 (Highest Priority)**: Experimental phase-diagram / point-defect doping papers (`Ti-Ni-X`, `Ti-Pd-X`, `Beta-Ti`, `Fe-Pd`, `Heusler`, `Cu-based`) reporting $M_s$, $T_0/T_g$, and/or $x_c$.
     - **Tier 2**: Experimental elastocaloric / superelastic / cold-rolled / nanoprecipitate STG papers.
     - **Tier 3**: Review papers (used for cross-checking $x_c$ tables and identifying missing alloy families to supplement).
     - **Tier 4**: Pure theory / phase-field / MD / Monte Carlo papers (marked `excluded_non_exp` in `sources.csv` unless they tabulate verified experimental values with original references—in which case cite the original experimental DOI!).

2. **PDF Text Pre-Extraction (`scripts/02_extract_pdf_text.py`)**
   - Extracts page-indexed text (`[Page N]`) and highlights candidate hits for `Vogel-Fulcher`, `T0`, `Tg`, `Ms`, `xc`, `DMA`, `ΔT`, and `hysteresis`.
   - Output is saved under `data/interim/pdf_text/<zotero_key>.json` (gitignored).

3. **Batch Extraction Rules (Anti-Hallucination Checklist)**
   - **Unit normalization**: Convert all °C to K via $T(\text{K}) = T(^\circ\text{C}) + 273.15$. Record exact original value in `notes` if rounded.
   - **Composition normalization**: Always convert weight percent (wt.%) to **atomic percent (at.%)** and record the original wt.% string in `notes`. Verify elemental fractions sum to $100 \pm 0.5\text{ at.\%}$.
   - **Never conflate $T_g(\omega)$ with $T_0$**:
     - `T0_K` is ONLY the ideal Vogel-Fulcher freezing temperature $T_0$ obtained by fitting multi-frequency DMA/AC-susceptibility data.
     - Single-frequency storage-modulus dip / $\tan\delta$ peak temperature goes into `Tg_K` together with `Tg_freq_Hz` (usually `1.0`).
   - **Critical concentration $x_c$ bracketing**:
     - If a paper explicitly states $x_c$ (e.g., `xc = 1.3 at.% Ni excess` or `xc = 5.5 at.% Fe`), record it with `confidence = high`.
     - If $x_c$ is only bracketed between the highest MT composition $x_1$ and lowest STG composition $x_2$, set `xc_at_pct = (x1 + x2)/2`, `xc_uncertainty_at_pct = (x2 - x1)/2`, and explain in `evidence_quote`.
   - **Secondary citation ban**: If a review paper quotes $T_0$ from Sarkar 2005, attribute the row to Sarkar 2005's DOI, NOT the review's DOI.
   - **Provenance mandatory**: Every row MUST have `evidence_location` (page + Table/Fig) and `evidence_quote`.

4. **Supplementing Underrepresented Families (Direction A Gap-Fill)**
   - Target ~20–30 high-quality experimental papers outside the initial Zotero library to strengthen Leave-One-Family-Out CV:
     - **Cu-based STG**: `Cu-Al-Ni`, `Cu-Zn-Al`, `Cu-Al-Mn` strain glass / glassy tweed phase diagrams.
     - **Fe-based STG**: `Fe-Pd`, `Fe-Ni-Co-Ti`, `Fe-Mn-Si` / `Fe-Ga` strain glass series.
     - **Heusler STG**: `Ni-Mn-In`, `Ni-Mn-Sn`, `Ni-Co-Mn-Ga`, `Ni-Fe-Ga`, `Co-Ni-Ga` point-defect series.
   - Add them to `sources.csv` with `source_origin = supplement_cu / supplement_fepd / supplement_heusler` and the exact same provenance rules.

5. **Validation Gate After Every Batch of 10–15 Papers**
   ```bash
   uv run python scripts/03_validate_db.py
   ```
   Do not proceed to the next batch until validation exits `0`.
