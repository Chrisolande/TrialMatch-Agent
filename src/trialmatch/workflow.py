"""LLM-as-Code concurrent batch pipeline (2606.15874) + LangGraph HITL interrupt loop."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from trialmatch.config import Settings, get_settings
from trialmatch.criteria import NotEnoughInformationError, parse_trial_criteria_quarantined
from trialmatch.gateway import LLMGateway
from trialmatch.judge import evaluate_trial, rank_trial_fits
from trialmatch.memory import PolicyPlaybook
from trialmatch.models import (
    AuditTrace,
    PatientProfile,
    SourceManifest,
    TrialFit,
    TrialRecord,
    VersionStamp,
)
from trialmatch.report import build_dual_report
from trialmatch.retrieval import hybrid_retrieve, prefilter_trials


async def _evaluate_single_branch(
    patient: PatientProfile,
    trial: TrialRecord,
    gateway: LLMGateway,
    policy_text: str,
) -> tuple[TrialFit, int, bool, str | None, dict[str, int]]:
    """Isolated DAG frame (O(depth)): parse via CaMeL Q-LLM, then judge 1 trial."""
    branch_tokens: dict[str, int] = {}
    try:
        parsed = await parse_trial_criteria_quarantined(trial, gateway)
    except NotEnoughInformationError as exc:
        return (
            TrialFit(
                nct_id=trial.nct_id,
                title=trial.title,
                fit_score=0,
                confidence=0.0,
                missing_information=["Eligibility criteria could not be parsed cleanly."],
                rationale="Insufficient structured criteria available for automated review.",
            ),
            0,
            True,
            str(exc),
            branch_tokens,
        )
    fit, downgraded, fallback = await evaluate_trial(
        patient,
        trial,
        parsed,
        gateway,
        policy_text=policy_text,
        slot_tokens_out=branch_tokens,
    )
    return fit, downgraded, fallback, None, branch_tokens


async def run_matching_pipeline(
    patient: PatientProfile,
    corpus: list[TrialRecord],
    gateway: LLMGateway,
    *,
    playbook: PolicyPlaybook | None = None,
    settings: Settings | None = None,
    run_id: str | None = None,
    manifests: list[SourceManifest] | None = None,
) -> tuple[str, AuditTrace, list[TrialFit]]:
    """Code-owned async workflow: retrieve -> prefilter -> gather(trial) -> rank -> dual report."""
    cfg = settings or get_settings()
    active_run_id = run_id or uuid.uuid4().hex[:12]
    policy_text = playbook.render_for_prompt(exclude_case_id=patient.patient_id) if playbook else ""

    candidates = hybrid_retrieve(
        patient,
        corpus,
        top_k=cfg.max_trials_to_judge,
        threshold=cfg.hybrid_retrieval_threshold,
    )
    kept, dropped = prefilter_trials(patient, candidates)

    branches = await asyncio.gather(
        *[_evaluate_single_branch(patient, trial, gateway, policy_text) for trial in kept]
    )

    fits: list[TrialFit] = []
    total_downgraded = 0
    any_fallback = False
    warnings: list[str] = []
    claims_admitted = 0
    total_slot_tokens: dict[str, int] = {}

    for fit, downgraded, fallback, warn, branch_tokens in branches:
        fits.append(fit)
        total_downgraded += downgraded
        any_fallback = any_fallback or fallback
        claims_admitted += len(fit.claims)
        for slot, count in branch_tokens.items():
            total_slot_tokens[slot] = total_slot_tokens.get(slot, 0) + count
        if warn:
            warnings.append(warn)

    ranked = rank_trial_fits(fits)
    trace = AuditTrace(
        run_id=active_run_id,
        version=VersionStamp(
            code_version=cfg.code_version,
            prompt_version=cfg.prompt_version,
            model=cfg.reasoning_model,
            policy_version=playbook.version if playbook else "none",
            corpus_snapshot=cfg.corpus_snapshot,
        ),
        manifests=list(manifests or []),
        prefilter_dropped=dropped,
        slot_tokens=total_slot_tokens,
        claims_admitted=claims_admitted,
        claims_downgraded_unverified=total_downgraded,
        fallback_used=any_fallback,
        warnings=warnings,
    )
    reader_md, final_trace = build_dual_report(patient, ranked, trace)
    return reader_md, final_trace, ranked


class ReviewState(TypedDict):
    patient_id: str
    missing_items: list[str]
    clinician_response: dict[str, Any] | None
    status: str


def build_hitl_review_graph(checkpointer: Any | None = None) -> Any:
    """Compact LangGraph HITL pause/resume workflow using native interrupt()."""

    def review_node(state: ReviewState) -> dict[str, Any]:
        if not state.get("missing_items"):
            return {"status": "approved", "clinician_response": None}
        response = interrupt(
            {
                "patient_id": state["patient_id"],
                "missing_items": state["missing_items"],
                "prompt": "Provide missing clinical details or approve proceeding with uncertainty.",
            }
        )
        return {"clinician_response": response, "status": "reviewed"}

    builder = StateGraph(ReviewState)
    builder.add_node("clinician_review", review_node)
    builder.add_edge(START, "clinician_review")
    builder.add_edge("clinician_review", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())
