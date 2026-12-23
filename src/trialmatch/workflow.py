"""LLM-as-Code concurrent batch pipeline (2606.15874) + LangGraph HITL interrupt loop."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from trialmatch.config import Settings, get_settings
from trialmatch.criteria import NotEnoughInformationError, parse_trial_criteria_quarantined
from trialmatch.gateway import LLMGateway
from trialmatch.judge import evaluate_trial, rank_trial_fits
from trialmatch.memory import PatientMemoryStore, PolicyPlaybook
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


class ReviewState(TypedDict, total=False):
    patient_id: str
    missing_items: list[str]
    clinician_response: dict[str, Any] | None
    status: str
    reader_md: str
    audit_trace: AuditTrace | None
    fits: list[TrialFit]


def build_hitl_review_graph(
    checkpointer: Any | None = None,
    *,
    patient: PatientProfile | None = None,
    trials: list[TrialRecord] | None = None,
    gateway: LLMGateway | None = None,
    playbook: PolicyPlaybook | None = None,
    memory_store: PatientMemoryStore | None = None,
) -> Any:
    """Native 2-node LangGraph HITL workflow: interrupt() -> Command(goto='rescore'|END)."""
    can_rescore = patient is not None and trials is not None and gateway is not None

    def review_node(state: ReviewState) -> Command[Literal["rescore", "__end__"]]:
        if not state.get("missing_items"):
            return Command(
                update={"status": "approved", "clinician_response": None}, goto="__end__"
            )
        response = interrupt(
            {
                "patient_id": state["patient_id"],
                "missing_items": state["missing_items"],
                "prompt": "Provide missing clinical details or approve proceeding with uncertainty.",
            }
        )
        approved = isinstance(response, dict) and bool(response.get("approved"))
        note = str(response.get("note", "")).strip() if isinstance(response, dict) else ""
        target: Literal["rescore", "__end__"] = (
            "rescore" if (can_rescore and approved and note) else "__end__"
        )
        return Command(update={"clinician_response": response, "status": "reviewed"}, goto=target)

    async def rescore_node(state: ReviewState) -> dict[str, Any]:
        if patient is None or trials is None or gateway is None:
            return {"status": "reviewed"}
        resp = state.get("clinician_response") or {}
        note = str(resp.get("note", "")).strip()
        prior_trace = state.get("audit_trace")
        if prior_trace is None:
            return {"status": "reviewed"}
        reader_md, updated_trace, ranked = await rescore_with_clinician_update(
            patient,
            trials,
            state.get("fits", []),
            prior_trace,
            note,
            gateway,
            playbook=playbook,
            memory_store=memory_store,
        )
        return {
            "status": "rescored",
            "reader_md": reader_md,
            "audit_trace": updated_trace,
            "fits": ranked,
        }

    builder = StateGraph(ReviewState)
    builder.add_node("clinician_review", review_node)
    builder.add_node("rescore", rescore_node)
    builder.add_edge(START, "clinician_review")
    builder.add_edge("rescore", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


async def rescore_with_clinician_update(
    patient: PatientProfile,
    trials: list[TrialRecord],
    prior_fits: list[TrialFit],
    prior_trace: AuditTrace,
    clinician_note: str,
    gateway: LLMGateway,
    *,
    playbook: PolicyPlaybook | None = None,
    memory_store: PatientMemoryStore | None = None,
) -> tuple[str, AuditTrace, list[TrialFit]]:
    """Patch patient context with clinician HITL reply, re-evaluate uncertain trials, and re-rank."""
    note = clinician_note.strip()
    if not note:
        reader_md, final_trace = build_dual_report(patient, prior_fits, prior_trace)
        return reader_md, final_trace, prior_fits

    updated_note = f"{patient.clinical_note.strip()}\nClinician update: {note}".strip()
    updated_patient = patient.model_copy(update={"clinical_note": updated_note})
    if memory_store is not None:
        memory_store.add_note(
            f"hitl-{prior_trace.run_id}",
            note,
            keywords=[w.lower() for w in note.split() if len(w) > 2][:6],
            tags=["hitl", "clinician_update"],
            context="HITL review supplement",
        )

    uncertain_ids = {f.nct_id for f in prior_fits if f.missing_information}
    by_id = {t.nct_id: t for t in trials}
    policy_text = (
        playbook.render_for_prompt(exclude_case_id=patient.patient_id) if playbook else ""
    )
    targets = [by_id[tid] for tid in uncertain_ids if tid in by_id]
    branches = await asyncio.gather(
        *[_evaluate_single_branch(updated_patient, t, gateway, policy_text) for t in targets]
    )

    refreshed = {fit.nct_id: fit for fit, _, _, _, _ in branches}
    merged = [refreshed.get(f.nct_id, f) for f in prior_fits]
    ranked = rank_trial_fits(merged)

    new_tokens = dict(prior_trace.slot_tokens)
    extra_downgraded = 0
    for _, downgraded, _, _, b_tokens in branches:
        extra_downgraded += downgraded
        for slot, count in b_tokens.items():
            new_tokens[slot] = new_tokens.get(slot, 0) + count

    updated_trace = prior_trace.model_copy(
        update={
            "slot_tokens": new_tokens,
            "claims_admitted": sum(len(f.claims) for f in ranked),
            "claims_downgraded_unverified": prior_trace.claims_downgraded_unverified
            + extra_downgraded,
            "warnings": [*prior_trace.warnings, f"hitl_rescored:{len(targets)}_trials"],
        }
    )
    reader_md, final_trace = build_dual_report(updated_patient, ranked, updated_trace)
    return reader_md, final_trace, ranked
