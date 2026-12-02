"""Pydantic v2 schemas, canonical CSV columns, and formula parser for StrainGlassDB."""

from __future__ import annotations

import re
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

# Canonical CSV column orders
SOURCE_COLUMNS = [
    "source_id",
    "zotero_key",
    "doi",
    "first_author",
    "year",
    "journal",
    "title",
    "paper_type",
    "alloy_family_hint",
    "source_origin",
    "has_local_pdf",
    "extraction_status",
    "notes",
]

SAMPLE_COLUMNS = [
    "sample_id",
    "source_id",
    "doi",
    "alloy_family",
    "alloy_system",
    "base_system",
    "formula_raw",
    "dopant_element",
    "dopant_at_pct",
    "defect_mechanism",
    "processing_state",
    "anneal_temp_K",
    "anneal_time_h",
    "cold_work_pct",
    "parent_structure",
    "martensite_structure",
    "phase_state",
    "Ms_K",
    "Mf_K",
    "As_K",
    "Af_K",
    "T0_K",
    "Tg_K",
    "Tg_freq_Hz",
    "Ea_meV",
    "T_nd_K",
    "method_T",
    "evidence_location",
    "evidence_quote",
    "digitized_flag",
    "confidence",
    "verified_by",
    "notes",
    "series_id",
    "stg_evidence_tier",
    "Ms_branch",
    "Ms_scan_mode",
]

SYSTEM_XC_COLUMNS = [
    "series_id",
    "source_id",
    "doi",
    "alloy_family",
    "alloy_system",
    "host_formula",
    "dopant_species",
    "replaced_species",
    "defect_mechanism",
    "parent_Ms_K",
    "xc_at_pct",
    "xc_uncertainty_at_pct",
    "T0_at_xc_K",
    "Tg_1Hz_at_xc_K",
    "dMs_dx_K_per_atpct",
    "processing_condition",
    "evidence_location",
    "evidence_quote",
    "confidence",
    "notes",
    "boundary_type",
    "x_ref_at_pct",
    "x_mt_max_at_pct",
    "x_stg_min_at_pct",
    "host_ms_source",
    "mt_sample_id",
    "stg_sample_id",
]

ELASTOCALORIC_COLUMNS = [
    "ece_id",
    "sample_id",
    "source_id",
    "doi",
    "test_mode",
    "applied_strain_pct",
    "applied_stress_MPa",
    "strain_rate_s_inv",
    "delta_T_ad_max_K",
    "T_test_min_K",
    "T_test_max_K",
    "ece_window_width_K",
    "window_criterion",
    "hysteresis_stress_MPa",
    "hysteresis_energy_MJ_m3",
    "recoverable_strain_pct",
    "evidence_location",
    "evidence_quote",
    "confidence",
    "notes",
]

AlloyFamily = Literal[
    "Ti-Ni-X",
    "Ti-Pd-X",
    "Beta-Ti",
    "Fe-Pd",
    "Heusler-NiMnX",
    "Heusler-NiFeGa",
    "Heusler-CoNiGa",
    "Cu-Al-X",
    "Cu-Zn-X",
    "Au-Cu-Al",
    "Other-Metallic",
]

DefectMechanism = Literal[
    "point_defect",
    "nanoprecipitate",
    "cold_work_dislocation",
    "grain_size",
    "multicomponent_hea",
    "hybrid",
]

ProcessingState = Literal[
    "solution_treated",
    "as_cast",
    "aged",
    "cold_rolled",
    "annealed",
    "single_crystal",
    "other",
]

PhaseState = Literal["MT", "Crossover", "STG", "Parent", "Premartensite"]
MethodT = Literal["DMA", "DSC", "XRD", "Resistivity", "TEM", "SQUID", "Mixed"]
Confidence = Literal["high", "medium", "low"]

_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)|(\()|(\))(\d*(?:\.\d+)?)")


def normalize_doi(doi: str) -> str:
    """Canonicalize DOI strings by stripping URL prefixes and lowercasing."""
    d = doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if d.lower().startswith(prefix):
            d = d[len(prefix):]
    return d.strip().lower()


def parse_formula(formula: str) -> dict[str, float]:
    """Parse an atomic-percent alloy formula into {element: amount}.

    Supports:
    - Simple formulas: 'Ti50Ni44Fe6', 'Ti48.5Ni51.5'
    - Grouping with multiplier 1: 'Ti50(Pd42Cr8)' -> Ti:50, Pd:42, Cr:8
    - Metallurgical percentage grouping: '(Ti50Ni50)95Nb5' -> Ti:47.5, Ni:47.5, Nb:5
      (when a parenthesized group sums to ~100 and carries an outer count,
      it is interpreted as a fractional alloy percentage).
    """
    cleaned = formula.strip().replace(" ", "").replace("–", "").replace("-", "")
    if not cleaned:
        raise ValueError("Empty formula")

    stack: list[dict[str, float]] = [{}]
    pos = 0
    for m in _TOKEN_RE.finditer(cleaned):
        if m.start() != pos:
            raise ValueError(f"Unparseable token at position {pos} in formula '{formula}'")
        pos = m.end()
        elem, num, lparen, rparen, mult_str = m.groups()
        if elem:
            val = float(num) if num else 1.0
            stack[-1][elem] = stack[-1].get(elem, 0.0) + val
        elif lparen:
            stack.append({})
        elif rparen:
            if len(stack) < 2:
                raise ValueError(f"Unmatched ')' in formula '{formula}'")
            group = stack.pop()
            mult = float(mult_str) if mult_str else 1.0
            group_sum = sum(group.values())
            # Metallurgical convention: (Ti50Ni50)95Nb5 means 95 at.% of Ti50Ni50
            if mult_str and abs(group_sum - 100.0) <= 1.0:
                scale = mult / group_sum
            else:
                scale = mult
            for k, v in group.items():
                stack[-1][k] = stack[-1].get(k, 0.0) + v * scale

    if pos != len(cleaned):
        raise ValueError(f"Trailing unparseable text '{cleaned[pos:]}' in formula '{formula}'")
    if len(stack) != 1:
        raise ValueError(f"Unmatched '(' in formula '{formula}'")
    if not stack[0]:
        raise ValueError(f"No elements found in formula '{formula}'")
    return stack[0]


def formula_to_atomic_fractions(formula: str, tol_at_pct: float = 0.5) -> dict[str, float]:
    """Parse formula, check sum ~= 100 at.% (or unit stoichiometry if small integers), return fractions summing to 1."""
    comp = parse_formula(formula)
    total = sum(comp.values())
    if abs(total - 100.0) > tol_at_pct:
        raise ValueError(
            f"Formula '{formula}' sums to {total:.3f} at.% (expected 100 +/- {tol_at_pct} at.%)"
        )
    return {el: amt / total for el, amt in comp.items()}


class SourceRecord(BaseModel):
    source_id: str = Field(min_length=3)
    zotero_key: Optional[str] = None
    doi: str = Field(min_length=5)
    first_author: str = Field(min_length=1)
    year: int = Field(ge=1980, le=2030)
    journal: Optional[str] = None
    title: str = Field(min_length=3)
    paper_type: Literal["experimental", "mixed", "review", "theory_sim"]
    alloy_family_hint: Optional[str] = None
    source_origin: Literal[
        "zotero_core",
        "supplement_cu",
        "supplement_heusler",
        "supplement_fepd",
        "supplement_other",
        "lab_dma",
    ]
    has_local_pdf: bool
    extraction_status: Literal[
        "pending",
        "extracted",
        "verified",
        "excluded_non_exp",
        "excluded_out_of_scope",
    ]
    notes: Optional[str] = None

    @field_validator("doi")
    @classmethod
    def _clean_doi(cls, v: str) -> str:
        d = normalize_doi(v)
        if not d.startswith("10."):
            raise ValueError(f"DOI '{v}' does not start with '10.'")
        return d


class SampleRecord(BaseModel):
    sample_id: str = Field(min_length=3)
    source_id: str = Field(min_length=3)
    doi: str = Field(min_length=5)
    alloy_family: AlloyFamily
    alloy_system: str = Field(min_length=2)
    base_system: Optional[str] = None
    formula_raw: str = Field(min_length=2)
    dopant_element: Optional[str] = None
    dopant_at_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    defect_mechanism: DefectMechanism
    processing_state: ProcessingState
    anneal_temp_K: Optional[float] = Field(default=None, ge=250.0, le=2000.0)
    anneal_time_h: Optional[float] = Field(default=None, ge=0.0, le=10000.0)
    cold_work_pct: Optional[float] = Field(default=None, ge=0.0, le=99.9)
    parent_structure: Optional[Literal["B2", "BCC_beta", "L21", "FCC", "DO3", "other"]] = None
    martensite_structure: Optional[
        Literal["B19p", "B19", "R", "alpha_dp", "FCT", "2H_18R", "L10", "other"]
    ] = None
    phase_state: PhaseState
    Ms_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    Mf_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    As_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    Af_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    T0_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    Tg_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    Tg_freq_Hz: Optional[float] = Field(default=None, gt=0.0, le=1e7)
    Ea_meV: Optional[float] = Field(default=None, gt=0.0, le=5000.0)
    T_nd_K: Optional[float] = Field(default=None, ge=10.0, le=1500.0)
    method_T: MethodT
    evidence_location: str = Field(min_length=2)
    evidence_quote: str = Field(min_length=5)
    digitized_flag: bool
    confidence: Confidence
    verified_by: Optional[str] = None
    notes: Optional[str] = None
    series_id: Optional[str] = None
    stg_evidence_tier: Optional[
        Literal["vf_confirmed", "dma_dispersive_no_vf", "stg_like_or_indirect", "not_applicable"]
    ] = None
    Ms_branch: Optional[
        Literal["B2_B19p", "B2_B19", "B2_R", "R_B19p", "BCC_alpha_dp", "L21_M", "FCC_FCT", "other"]
    ] = None
    Ms_scan_mode: Optional[
        Literal["cooling_onset", "cooling_peak_or_dip", "warming_or_mixed", "other"]
    ] = None

    @field_validator("doi")
    @classmethod
    def _clean_doi(cls, v: str) -> str:
        return normalize_doi(v)

    @field_validator("formula_raw")
    @classmethod
    def _validate_formula(cls, v: str) -> str:
        formula_to_atomic_fractions(v)
        return v.strip()

    @model_validator(mode="after")
    def _check_physics(self) -> "SampleRecord":
        if self.T0_K is not None and self.Tg_K is not None:
            if not (self.Tg_K > self.T0_K):
                raise ValueError(f"Physical violation: Tg_K ({self.Tg_K}) must be > T0_K ({self.T0_K})")
            if (self.Tg_K - self.T0_K) > 150.0:
                raise ValueError(
                    f"Suspiciously large Tg_K - T0_K = {self.Tg_K - self.T0_K:.1f} K (>150 K); verify VF fit"
                )
        if self.Ms_K is not None and self.Mf_K is not None and self.Ms_K < self.Mf_K:
            raise ValueError(f"Physical violation: Ms_K ({self.Ms_K}) < Mf_K ({self.Mf_K})")
        if self.Af_K is not None and self.As_K is not None and self.Af_K < self.As_K:
            raise ValueError(f"Physical violation: Af_K ({self.Af_K}) < As_K ({self.As_K})")
        if self.Tg_K is not None and self.Tg_freq_Hz is None:
            raise ValueError("Tg_K provided without Tg_freq_Hz; frequency is required for dynamic Tg(w)")
        return self


class SystemXcRecord(BaseModel):
    series_id: str = Field(min_length=3)
    source_id: str = Field(min_length=3)
    doi: str = Field(min_length=5)
    alloy_family: AlloyFamily
    alloy_system: str = Field(min_length=2)
    host_formula: str = Field(min_length=2)
    dopant_species: str = Field(min_length=1, max_length=2)
    replaced_species: Optional[str] = Field(default=None, max_length=2)
    defect_mechanism: DefectMechanism
    parent_Ms_K: float = Field(ge=10.0, le=1200.0)
    xc_at_pct: float = Field(gt=0.0, le=50.0)
    xc_uncertainty_at_pct: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    T0_at_xc_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    Tg_1Hz_at_xc_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    dMs_dx_K_per_atpct: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    processing_condition: Optional[str] = None
    evidence_location: str = Field(min_length=2)
    evidence_quote: str = Field(min_length=5)
    confidence: Confidence
    notes: Optional[str] = None
    boundary_type: Optional[
        Literal["mt_vanishing_to_vf_stg", "mt_vanishing_to_crossover", "prm_vanishing_to_vf_stg", "mt_vanishing_no_vf"]
    ] = None
    x_ref_at_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    x_mt_max_at_pct: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    x_stg_min_at_pct: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    host_ms_source: Optional[Literal["same_paper_measured", "literature_anchor"]] = None
    mt_sample_id: Optional[str] = None
    stg_sample_id: Optional[str] = None

    @field_validator("doi")
    @classmethod
    def _clean_doi(cls, v: str) -> str:
        return normalize_doi(v)

    @field_validator("host_formula")
    @classmethod
    def _validate_host_formula(cls, v: str) -> str:
        formula_to_atomic_fractions(v)
        return v.strip()

    @model_validator(mode="after")
    def _check_t0_tg(self) -> "SystemXcRecord":
        if self.T0_at_xc_K is not None and self.Tg_1Hz_at_xc_K is not None:
            if not (self.Tg_1Hz_at_xc_K > self.T0_at_xc_K):
                raise ValueError(
                    f"Physical violation: Tg_1Hz_at_xc_K ({self.Tg_1Hz_at_xc_K}) <= T0_at_xc_K ({self.T0_at_xc_K})"
                )
        if self.x_mt_max_at_pct is not None and self.x_stg_min_at_pct is not None:
            if self.x_mt_max_at_pct > self.x_stg_min_at_pct + 1e-6:
                raise ValueError(
                    f"Invalid xc bracket: x_mt_max_at_pct ({self.x_mt_max_at_pct}) > x_stg_min_at_pct ({self.x_stg_min_at_pct})"
                )
        return self


class ElastocaloricRecord(BaseModel):
    ece_id: str = Field(min_length=3)
    sample_id: str = Field(min_length=3)
    source_id: str = Field(min_length=3)
    doi: str = Field(min_length=5)
    test_mode: Literal["compression", "tension", "bending", "torsion"]
    applied_strain_pct: Optional[float] = Field(default=None, gt=0.0, le=50.0)
    applied_stress_MPa: Optional[float] = Field(default=None, gt=0.0, le=5000.0)
    strain_rate_s_inv: Optional[float] = Field(default=None, gt=0.0, le=1000.0)
    delta_T_ad_max_K: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    T_test_min_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    T_test_max_K: Optional[float] = Field(default=None, ge=10.0, le=1200.0)
    ece_window_width_K: Optional[float] = Field(default=None, ge=0.0, le=1000.0)
    window_criterion: Optional[str] = None
    hysteresis_stress_MPa: Optional[float] = Field(default=None, ge=0.0, le=3000.0)
    hysteresis_energy_MJ_m3: Optional[float] = Field(default=None, ge=0.0, le=200.0)
    recoverable_strain_pct: Optional[float] = Field(default=None, ge=0.0, le=25.0)
    evidence_location: str = Field(min_length=2)
    evidence_quote: str = Field(min_length=5)
    confidence: Confidence
    notes: Optional[str] = None

    @field_validator("doi")
    @classmethod
    def _clean_doi(cls, v: str) -> str:
        return normalize_doi(v)

    @model_validator(mode="after")
    def _check_window(self) -> "ElastocaloricRecord":
        if self.T_test_min_K is not None and self.T_test_max_K is not None:
            if self.T_test_max_K < self.T_test_min_K:
                raise ValueError("T_test_max_K must be >= T_test_min_K")
        return self
