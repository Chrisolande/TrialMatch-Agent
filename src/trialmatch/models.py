"""Core domain schemas enforcing TrialGPT 2.0, CaMeL, ACE, and Prompts-to-Contracts invariants."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

RecommendationCategory = Literal["Highly Recommended", "Possible Match", "Low Fit"]
EligibilityStatus = Literal["POTENTIALLY_ELIGIBLE", "NOT_ELIGIBLE", "REQUIRES_REVIEW"]
CriterionStatus = Literal["MEETS", "FAILS", "UNCERTAIN"]
ProvenanceTrust = Literal["trusted", "untrusted"]


class LabValue(BaseModel):
    name: str
    value: float | str
    unit: str = ""
    collected_at: datetime | None = None

    def is_stale(self, *, max_age_days: int = 28, now: datetime | None = None) -> bool:
        if self.collected_at is None:
            return False
        ref = now or datetime.now(UTC)
        dt = self.collected_at if self.collected_at.tzinfo else self.collected_at.replace(tzinfo=UTC)
        return (ref - dt).days > max_age_days


class Medication(BaseModel):
    name: str = Field(min_length=1)
    dose: str = ""
    frequency: str = ""
    rxcui: str | None = None


class PatientProfile(BaseModel):
    """Specialty-agnostic patient model aligned with FHIR/Phenopackets core fields."""

    patient_id: str = "anonymous"
    age: int = Field(ge=0, le=120)
    sex: Literal["male", "female", "other", "unknown"] = "unknown"
    primary_condition: str = Field(min_length=1)
    conditions: list[str] = Field(default_factory=list)
    biomarkers: list[str] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    labs: list[LabValue] = Field(default_factory=list)
    prior_treatments: list[str] = Field(default_factory=list)
    clinical_note: str = ""


class TrialRecord(BaseModel):
    """Structured ClinicalTrials.gov v2 study record."""

    nct_id: str = Field(min_length=3)
    title: str
    status: str = "UNKNOWN"
    phase: str = ""
    conditions: list[str] = Field(default_factory=list)
    interventions: list[str] = Field(default_factory=list)
    min_age_years: int | None = None
    max_age_years: int | None = None
    sex: Literal["ALL", "MALE", "FEMALE"] = "ALL"
    eligibility_text: str = ""
    locations: list[str] = Field(default_factory=list)


class SourceManifest(BaseModel):
    """Admission gate metadata (From Prompts to Contracts, 2607.08028)."""

    source_id: str
    source_type: Literal["ctgov", "pubmed", "rxnorm", "patient_record"]
    locator: str
    content_sha256: str
    trust: ProvenanceTrust
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SourceBackedClaim(BaseModel):
    """Atomic, provenance-bound eligibility assertion admitted by code."""

    claim_id: str
    trial_id: str
    criterion_text: str
    criterion_type: Literal["inclusion", "exclusion"] = "inclusion"
    is_hard_exclusion: bool = False
    status: CriterionStatus
    patient_quote: str = ""
    protocol_quote: str = ""
    quote_verified: bool = False
    rationale: str = ""


class TrialFit(BaseModel):
    """TrialGPT 2.0 strict output contract: fit_score (0-100) + confidence (0-1 tie-breaker)."""

    nct_id: str
    title: str = ""
    fit_score: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0)
    category: RecommendationCategory = "Low Fit"
    eligibility_status: EligibilityStatus = "REQUIRES_REVIEW"
    criterion_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    eligible_reasons: list[str] = Field(default_factory=list)
    ineligible_reasons: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    rationale: str = ""
    claims: list[SourceBackedClaim] = Field(default_factory=list)
    disqualified_by_prefilter: bool = False

    @model_validator(mode="after")
    def _enforce_trialgpt2_invariants(self) -> TrialFit:
        """Deterministically assign eligibility_status & category from verified claims/rules."""
        has_hard_failure = (
            any(c.is_hard_exclusion and c.status == "FAILS" for c in self.claims)
            or self.disqualified_by_prefilter
        )
        has_any_failure = any(c.status == "FAILS" for c in self.claims)
        has_uncertain = any(c.status == "UNCERTAIN" for c in self.claims)
        incomplete = bool(self.missing_information) or (
            0.0 < self.criterion_coverage < 1.0
        )

        if has_hard_failure:
            self.fit_score = min(self.fit_score, 20)
            self.eligibility_status = "NOT_ELIGIBLE"
        elif has_any_failure:
            self.fit_score = min(self.fit_score, 50)
            self.eligibility_status = "NOT_ELIGIBLE"
        elif has_uncertain or incomplete:
            if incomplete:
                self.fit_score = min(self.fit_score, 89)
            self.eligibility_status = "REQUIRES_REVIEW"
        elif self.claims and all(c.status == "MEETS" for c in self.claims):
            self.eligibility_status = "POTENTIALLY_ELIGIBLE"
        else:
            self.eligibility_status = "REQUIRES_REVIEW"

        if self.fit_score > 90:
            self.category = "Highly Recommended"
        elif self.fit_score >= 80:
            self.category = "Possible Match"
        else:
            self.category = "Low Fit"
        return self


class PolicyBullet(BaseModel):
    """ACE itemized playbook entry (arXiv:2510.04618)."""

    bullet_id: str
    content: str
    helpful_count: int = 0
    harmful_count: int = 0
    tags: list[str] = Field(default_factory=list)


class VersionStamp(BaseModel):
    """TrialGPT 2.0 versioned system configuration metadata."""

    code_version: str
    prompt_version: str
    model: str
    policy_version: str
    corpus_snapshot: str


class ExecutionEvent(BaseModel):
    """Real per-node execution trace entry (no synthetic success traces)."""

    node_name: str
    success: bool
    recovered: bool = False
    error_type: str | None = None


class AuditTrace(BaseModel):
    """Internal audit artifact kept strictly separate from reader-facing text (2607.08028)."""

    run_id: str
    version: VersionStamp
    manifests: list[SourceManifest] = Field(default_factory=list)
    prefilter_dropped: dict[str, str] = Field(default_factory=dict)
    slot_tokens: dict[str, int] = Field(default_factory=dict)
    events: list[ExecutionEvent] = Field(default_factory=list)
    claims_admitted: int = 0
    claims_downgraded_unverified: int = 0
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)
