"""Phase 4 tests: ACE deltas & anti-leakage, A-MEM superseding, Fernet, full pipeline, HITL, SSRF."""

import json
import socket
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import typer
from cryptography.fernet import Fernet
from langgraph.types import Command

from trialmatch.cli import build_webhook_payload, validate_webhook_url
from trialmatch.config import Settings
from trialmatch.gateway import LLMGateway
from trialmatch.memory import (
    PatientMemoryStore,
    PolicyPlaybook,
    decrypt_json,
    encrypt_json,
    validate_fernet_key,
)
from trialmatch.models import PatientProfile, TrialFit, TrialRecord
from trialmatch.workflow import build_hitl_review_graph, run_matching_pipeline


def test_ace_playbook_delta_merge_and_anti_leakage() -> None:
    pb = PolicyPlaybook(version="p2")
    pb.apply_delta("b1", "Prioritize KRAS G12C combos", helpful_delta=1, source_case_id="case_A")
    pb.apply_delta("b1", helpful_delta=2, source_case_id="case_B")
    # Excluded when evaluating case_A (no evaluation leakage)
    assert "b1" not in pb.render_for_prompt(exclude_case_id="case_A")
    assert "(+3/-0)" in pb.render_for_prompt(exclude_case_id="case_C")


def test_amem_links_and_supersedes_older_lab_note() -> None:
    store = PatientMemoryStore()
    old_t = datetime.now(UTC) - timedelta(days=30)
    store.add_note("n1", "ANC 2100/mcL", keywords=["ANC", "lab"], tags=["hematology"], timestamp=old_t)
    new_note = store.add_note("n2", "ANC 3400/mcL", keywords=["ANC", "lab"], tags=["hematology"])
    assert "n1" in new_note.links
    active = store.active_notes()
    assert [n.note_id for n in active] == ["n2"]


def test_fernet_key_validation_and_roundtrip() -> None:
    with pytest.raises(RuntimeError, match="32 bytes"):
        validate_fernet_key("dGVzdA==")
    key = validate_fernet_key(Fernet.generate_key().decode())
    fernet = Fernet(key)
    token = encrypt_json({"ok": True, "score": 91}, fernet)
    assert decrypt_json(token, fernet) == {"ok": True, "score": 91}
    assert decrypt_json("corrupted", fernet) is None


async def test_run_matching_pipeline_end_to_end_offline() -> None:
    async def fake_llm(messages: list[dict[str, str]], model: str) -> str:
        sys_msg = messages[0]["content"]
        if "quarantined data parser" in sys_msg:
            return json.dumps(
                {
                    "have_enough_information": True,
                    "inclusion": [{"text": "KRAS G12C mutant", "category": "biomarker"}],
                    "exclusion": [],
                }
            )
        return json.dumps(
            {
                "fit_score": 93,
                "confidence": 0.92,
                "eligible_reasons": ["KRAS G12C match"],
                "missing_information": ["Recent brain MRI"],
                "rationale": "Strong biomarker alignment.",
                "claims": [
                    {
                        "criterion_text": "KRAS G12C mutant",
                        "criterion_type": "inclusion",
                        "is_hard_exclusion": False,
                        "status": "MEETS",
                        "patient_quote": "KRAS G12C mutant",
                        "protocol_quote": "KRAS G12C mutant",
                    }
                ],
            }
        )

    patient = PatientProfile(
        patient_id="p-1",
        age=58,
        sex="male",
        primary_condition="NSCLC",
        biomarkers=["KRAS G12C mutant"],
    )
    corpus = [
        TrialRecord(
            nct_id="NCT100",
            title="KRAS Trial",
            status="RECRUITING",
            min_age_years=18,
            eligibility_text="Inclusion: KRAS G12C mutant.",
        ),
        TrialRecord(
            nct_id="NCT_CLOSED",
            title="Closed Trial",
            status="COMPLETED",
        ),
    ]
    pb = PolicyPlaybook(version="p1")
    pb.apply_delta("b1", "Check molecular status first", helpful_delta=1, source_case_id="other")
    gw = LLMGateway(settings=Settings(llm_provider="ollama"), caller=fake_llm)

    reader_md, trace, fits = await run_matching_pipeline(patient, corpus, gw, playbook=pb)
    assert len(fits) == 1
    assert fits[0].nct_id == "NCT100"
    assert fits[0].eligibility_status == "REQUIRES_REVIEW"
    assert fits[0].category == "Possible Match"
    assert fits[0].fit_score == 89
    assert len(trace.events) == 2
    assert all(ev.success for ev in trace.events)
    assert trace.prefilter_dropped["NCT_CLOSED"] == "inactive_status:COMPLETED"
    assert trace.claims_admitted == 1
    assert trace.claims_downgraded_unverified == 0
    assert "NCT100" in reader_md
    assert "content_sha256" not in reader_md


def test_hitl_review_graph_interrupt_and_resume() -> None:
    graph = build_hitl_review_graph()
    cfg = {"configurable": {"thread_id": "review-1"}}
    paused = graph.invoke(
        {"patient_id": "p-1", "missing_items": ["Brain MRI"], "clinician_response": None, "status": "pending"},
        config=cfg,
        version="v2",
    )
    assert len(paused.interrupts) == 1
    resumed = graph.invoke(Command(resume={"approved": True, "note": "MRI scheduled"}), config=cfg, version="v2")
    assert resumed.value["status"] == "reviewed"
    assert resumed.value["clinician_response"]["approved"] is True


def test_webhook_dns_ssrf_and_metadata_only_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host: str, port: Any, type: int = 0) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(typer.BadParameter, match="local or private address"):
        validate_webhook_url("https://rebind.example.com/hook")

    body, headers = build_webhook_payload(
        "run-1", [TrialFit(nct_id="NCT1", fit_score=95, confidence=0.9, rationale="SECRET PHI")]
    )
    decoded = json.loads(body)
    assert decoded["category_counts"] == {"Highly Recommended": 1}
    assert "SECRET PHI" not in body.decode()
    assert headers["Content-Type"] == "application/json"


def test_cli_match_hitl_interrupt_and_resume(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from trialmatch.cli import app
    from trialmatch.models import AuditTrace, SourceManifest, VersionStamp

    profile_file = tmp_path / "patient.json"
    audit_file = tmp_path / "audit.json"
    profile_file.write_text(
        json.dumps({"patient_id": "p-cli", "age": 55, "sex": "female", "primary_condition": "NSCLC"}),
        encoding="utf-8",
    )

    async def fake_fetch(
        condition: str, page_size: int = 20, max_pages: int = 2
    ) -> tuple[list[TrialRecord], SourceManifest]:
        return (
            [TrialRecord(nct_id="NCT200", title="Test", status="RECRUITING")],
            SourceManifest(
                source_id="ctgov:test",
                source_type="ctgov",
                locator="https://clinicaltrials.gov",
                content_sha256="abc",
                trust="untrusted",
            ),
        )

    async def fake_pipeline(*args: Any, **kwargs: Any) -> tuple[str, AuditTrace, list[TrialFit]]:
        trace = AuditTrace(
            run_id="hitl-cli-1",
            version=VersionStamp(
                code_version="2.0.0",
                prompt_version="v2.0",
                model="qwen2.5:7b",
                policy_version="none",
                corpus_snapshot="live",
            ),
        )
        fits = [
            TrialFit(
                nct_id="NCT200",
                fit_score=85,
                confidence=0.6,
                missing_information=["Baseline Brain MRI"],
            )
        ]
        return "# Report\nNCT200", trace, fits

    async def fake_rescore(
        patient: PatientProfile,
        trials: list[TrialRecord],
        prior_fits: list[TrialFit],
        prior_trace: AuditTrace,
        note: str,
        gw: Any,
        **kwargs: Any,
    ) -> tuple[str, AuditTrace, list[TrialFit]]:
        updated_fits = [TrialFit(nct_id="NCT200", fit_score=93, confidence=0.9)]
        updated_trace = prior_trace.model_copy(
            update={"warnings": [*prior_trace.warnings, "hitl_rescored:1_trials"]}
        )
        return "# Updated Report\nNCT200", updated_trace, updated_fits

    monkeypatch.setattr("trialmatch.cli.fetch_trials", fake_fetch)
    monkeypatch.setattr("trialmatch.cli.run_matching_pipeline", fake_pipeline)
    monkeypatch.setattr("trialmatch.workflow.rescore_with_clinician_update", fake_rescore)

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["match", str(profile_file), "--hitl", "--audit-out", str(audit_file)],
        input="y\nMRI ordered\n",
    )
    assert result.exit_code == 0, result.output
    assert "HITL review required" in result.output
    assert "Baseline Brain MRI" in result.output
    assert "HITL review recorded: status=rescored, approved=True" in result.output
    assert "Updated report after LangGraph HITL re-scoring:" in result.output
    audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
    assert "hitl_review:rescored:approved=True:note=MRI ordered" in audit_data["warnings"]
    assert "hitl_rescored:1_trials" in audit_data["warnings"]


async def test_langgraph_hitl_routes_natively_to_rescore_node() -> None:
    from trialmatch.models import AuditTrace, VersionStamp

    async def fake_llm(messages: list[dict[str, str]], model: str) -> str:
        sys_msg = messages[0]["content"]
        user_msg = messages[1]["content"]
        if "quarantined data parser" in sys_msg:
            return json.dumps(
                {
                    "have_enough_information": True,
                    "inclusion": [{"text": "ECOG 0-1", "category": "other"}],
                    "exclusion": [],
                }
            )
        has_ecog = "ecog=1" in user_msg.lower()
        return json.dumps(
            {
                "fit_score": 92 if has_ecog else 60,
                "confidence": 0.9 if has_ecog else 0.5,
                "missing_information": [] if has_ecog else ["ECOG"],
                "rationale": "Updated with ECOG=1" if has_ecog else "Missing ECOG",
                "claims": [],
            }
        )

    patient = PatientProfile(patient_id="p-hitl", age=54, sex="female", primary_condition="NSCLC")
    trial = TrialRecord(
        nct_id="NCT300",
        title="ECOG Trial",
        status="RECRUITING",
        eligibility_text="Inclusion: ECOG 0-1.",
    )
    prior_fit = TrialFit(
        nct_id="NCT300", title="ECOG Trial", fit_score=60, confidence=0.5, missing_information=["ECOG"]
    )
    prior_trace = AuditTrace(
        run_id="r-hitl",
        version=VersionStamp(
            code_version="2.0.0",
            prompt_version="v2.0",
            model="qwen2.5:7b",
            policy_version="none",
            corpus_snapshot="live",
        ),
    )
    store = PatientMemoryStore()
    gw = LLMGateway(settings=Settings(llm_provider="ollama"), caller=fake_llm)
    graph = build_hitl_review_graph(
        patient=patient, trials=[trial], gateway=gw, memory_store=store
    )
    cfg = {"configurable": {"thread_id": "lg-rescore-1"}}
    paused = await graph.ainvoke(
        {
            "patient_id": patient.patient_id,
            "missing_items": ["ECOG"],
            "clinician_response": None,
            "status": "pending",
            "reader_md": "",
            "audit_trace": prior_trace.model_dump(mode="json"),
            "fits": [prior_fit.model_dump(mode="json")],
        },
        config=cfg,
        version="v2",
    )
    assert len(paused.interrupts) == 1
    resumed = await graph.ainvoke(
        Command(resume={"approved": True, "note": "ECOG=1 confirmed"}),
        config=cfg,
        version="v2",
    )
    state = resumed.value
    assert state["status"] == "rescored"
    assert state["fits"][0]["fit_score"] == 92
    assert state["fits"][0]["category"] == "Highly Recommended"
    assert "hitl_rescored:1_trials" in state["audit_trace"]["warnings"]
    assert len(store.active_notes()) == 1
    assert "NCT300" in state["reader_md"]


async def test_durable_sqlite_hitl_survives_process_restart(tmp_path: Any) -> None:
    from trialmatch.memory import open_checkpointer
    from trialmatch.models import AuditTrace, VersionStamp

    db_file = tmp_path / "hitl_checkpoints.db"
    cfg = {"configurable": {"thread_id": "restart-thread-1"}}

    async def fake_llm(messages: list[dict[str, str]], model: str) -> str:
        sys_msg = messages[0]["content"]
        if "quarantined data parser" in sys_msg:
            return json.dumps(
                {
                    "have_enough_information": True,
                    "inclusion": [{"text": "ECOG 0-1", "category": "other"}],
                    "exclusion": [],
                }
            )
        return json.dumps(
            {
                "fit_score": 91,
                "confidence": 0.9,
                "missing_information": [],
                "rationale": "Confirmed after restart.",
                "claims": [
                    {
                        "criterion_text": "ECOG 0-1",
                        "criterion_type": "inclusion",
                        "is_hard_exclusion": False,
                        "status": "MEETS",
                        "patient_quote": "ECOG=1",
                        "protocol_quote": "ECOG 0-1",
                    }
                ],
            }
        )

    patient = PatientProfile(patient_id="p-restart", age=54, sex="female", primary_condition="NSCLC")
    trial = TrialRecord(
        nct_id="NCT400",
        title="Durable Trial",
        status="RECRUITING",
        eligibility_text="Inclusion: ECOG 0-1.",
    )
    prior_fit = TrialFit(
        nct_id="NCT400", title="Durable Trial", fit_score=60, confidence=0.5, missing_information=["ECOG"]
    )
    prior_trace = AuditTrace(
        run_id="r-restart",
        version=VersionStamp(
            code_version="2.0.0",
            prompt_version="v2.0",
            model="qwen2.5:7b",
            policy_version="none",
            corpus_snapshot="live",
        ),
    )
    gw = LLMGateway(settings=Settings(llm_provider="ollama"), caller=fake_llm)

    # Process 1: pause and exit context (closing SQLite connection)
    async with open_checkpointer(str(db_file)) as cp1:
        g1 = build_hitl_review_graph(checkpointer=cp1, patient=patient, trials=[trial], gateway=gw)
        paused = await g1.ainvoke(
            {
                "patient_id": patient.patient_id,
                "missing_items": ["ECOG"],
                "clinician_response": None,
                "status": "pending",
                "reader_md": "",
                "audit_trace": prior_trace.model_dump(mode="json"),
                "fits": [prior_fit.model_dump(mode="json")],
            },
            config=cfg,
            version="v2",
        )
        assert len(paused.interrupts) == 1

    # Process 2: fresh graph + fresh SQLite connection resumes seamlessly
    async with open_checkpointer(str(db_file)) as cp2:
        g2 = build_hitl_review_graph(checkpointer=cp2, patient=patient, trials=[trial], gateway=gw)
        resumed = await g2.ainvoke(
            Command(resume={"approved": True, "note": "ECOG=1"}),
            config=cfg,
            version="v2",
        )
        assert resumed.value["status"] == "rescored"
        assert resumed.value["fits"][0]["fit_score"] == 91
        assert resumed.value["fits"][0]["eligibility_status"] == "POTENTIALLY_ELIGIBLE"
