"""Offline tests for Phase 7: PHI de-identification in privacy.py and LLMGateway."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from trialmatch.config import Settings
from trialmatch.gateway import ContextBundle, LLMGateway
from trialmatch.privacy import redact_phi_text


class _DummyOut(BaseModel):
    eligible: bool


def test_redact_phi_masks_identifiers_and_preserves_clinical_facts() -> None:
    raw = (
        "Patient Name: Jane Doe, MRN: AB-987654, SSN 123-45-6789, "
        "DOB 1978-05-19, email jane.doe@example.org, phone (555) 234-5678, "
        "Address: 123 Main St, Boston, IP 192.168.1.42. "
        "Age 48, stage II solid tumor, eGFR 68 mL/min, ECOG 1, on metformin."
    )
    res = redact_phi_text(raw, use_presidio=False)
    for leak in ("Jane Doe", "AB-987654", "123-45-6789", "1978-05-19", "jane.doe@example.org", "555", "123 Main St", "192.168.1.42"):
        assert leak not in res.text
    for clinical in ("Age 48", "stage II solid tumor", "eGFR 68 mL/min", "ECOG 1", "metformin"):
        assert clinical in res.text
    assert res.total_redactions >= 8
    assert res.backend == "regex"


async def test_gateway_scrubs_patient_context_in_deidentified_mode() -> None:
    captured: list[list[dict[str, str]]] = []

    async def _fake_caller(messages: list[dict[str, str]], model_name: str) -> str:
        captured.append(messages)
        return '{"eligible": true}'

    cfg = Settings(
        llm_provider="kaggle",
        llm_privacy_mode="deidentified",
        clinical_data_external_llm_consent=True,
    )
    gw = LLMGateway(settings=cfg, caller=_fake_caller)
    out = await gw.invoke_structured(
        ContextBundle(
            system="Return JSON",
            patient="Name: John Smith, MRN: 998877, email john@clinic.org, ECOG 1.",
        ),
        _DummyOut,
        contains_phi=True,
        node_name="judge_test",
    )
    assert out.eligible is True
    sent_user = captured[0][1]["content"]
    assert "John Smith" not in sent_user
    assert "998877" not in sent_user
    assert "john@clinic.org" not in sent_user
    assert "<NAME>" in sent_user
    assert "<MRN>" in sent_user
    assert "<EMAIL>" in sent_user
    assert "ECOG 1" in sent_user


async def test_gateway_deidentified_still_requires_consent() -> None:
    async def _fake_caller(messages: list[dict[str, str]], model_name: str) -> str:
        return '{"eligible": true}'

    cfg = Settings(
        llm_provider="kaggle",
        llm_privacy_mode="deidentified",
        clinical_data_external_llm_consent=False,
    )
    gw = LLMGateway(settings=cfg, caller=_fake_caller)
    with pytest.raises(RuntimeError, match="CLINICAL_DATA_EXTERNAL_LLM_CONSENT"):
        await gw.invoke_structured(
            ContextBundle(system="Return JSON", patient="Name: John Smith"),
            _DummyOut,
            contains_phi=True,
        )


def test_redact_phi_uses_presidio_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeAnalyzer:
        def analyze(self, text: str, language: str) -> list[Any]:
            idx = text.find("Alice")
            return [SimpleNamespace(entity_type="PERSON", start=idx, end=idx + 5)] if idx >= 0 else []

    class _FakeAnonymizer:
        def anonymize(self, text: str, analyzer_results: list[Any], operators: dict[str, Any]) -> Any:
            return SimpleNamespace(text=text.replace("Alice", "<PERSON>"))

    monkeypatch.setattr(
        "trialmatch.privacy._load_presidio_engines",
        lambda: (_FakeAnalyzer(), _FakeAnonymizer(), lambda name, params: (name, params)),
    )
    res = redact_phi_text("Alice has MRN: 123456 and ECOG 0.", use_presidio=True)
    assert res.backend == "presidio+regex"
    assert "Alice" not in res.text
    assert "123456" not in res.text
    assert "<PERSON>" in res.text
    assert "<MRN>" in res.text
    assert "ECOG 0" in res.text


async def test_judge_verifies_quotes_against_redacted_text_in_deidentified_mode() -> None:
    from trialmatch.criteria import ParsedCriteriaOutput, ParsedCriterion
    from trialmatch.judge import evaluate_trial
    from trialmatch.models import PatientProfile, TrialRecord

    async def _fake_caller(messages: list[dict[str, str]], model_name: str) -> str:
        return (
            '{"fit_score": 92, "confidence": 0.9, '
            '"eligible_reasons": ["ECOG 1"], "ineligible_reasons": [], '
            '"missing_information": [], "rationale": "Strong fit.", '
            '"claims": [{"criterion_text": "ECOG 0-2", "criterion_type": "inclusion", '
            '"is_hard_exclusion": false, "status": "MEETS", '
            '"patient_quote": "DOB <DATE>, ECOG 1", '
            '"protocol_quote": "ECOG 0-2", "rationale": "Matches"}]}'
        )

    cfg = Settings(
        llm_provider="kaggle",
        llm_privacy_mode="deidentified",
        clinical_data_external_llm_consent=True,
    )
    gw = LLMGateway(settings=cfg, caller=_fake_caller)
    patient = PatientProfile(
        patient_id="p-deid",
        age=50,
        sex="female",
        primary_condition="NSCLC",
        clinical_note="DOB 1976-02-10, ECOG 1",
    )
    trial = TrialRecord(
        nct_id="NCT000999",
        title="Test Trial",
        status="RECRUITING",
        eligibility_text="Inclusion: ECOG 0-2",
    )
    parsed = ParsedCriteriaOutput(
        have_enough_information=True,
        inclusion=[ParsedCriterion(text="ECOG 0-2", category="other")],
    )
    tokens: dict[str, int] = {}
    fit, downgraded, fallback = await evaluate_trial(
        patient, trial, parsed, gw, slot_tokens_out=tokens
    )
    assert not fallback
    assert downgraded == 0
    assert fit.claims[0].quote_verified is True
    assert fit.claims[0].status == "MEETS"
    assert tokens.get("patient", 0) > 0


async def test_workflow_populates_audit_manifests_and_slot_tokens() -> None:
    import json

    from trialmatch.models import PatientProfile, SourceManifest, TrialRecord
    from trialmatch.workflow import run_matching_pipeline

    async def _fake_caller(messages: list[dict[str, str]], model_name: str) -> str:
        sys_msg = messages[0]["content"]
        if "quarantined data parser" in sys_msg:
            return json.dumps(
                {
                    "have_enough_information": True,
                    "inclusion": [{"text": "Age >= 18", "category": "age", "is_hard_exclusion": False}],
                    "exclusion": [],
                }
            )
        return json.dumps(
            {
                "fit_score": 88,
                "confidence": 0.85,
                "eligible_reasons": ["Age 50"],
                "ineligible_reasons": [],
                "missing_information": [],
                "rationale": "Possible match.",
                "claims": [],
            }
        )

    cfg = Settings(
        llm_provider="kaggle",
        llm_privacy_mode="deidentified",
        clinical_data_external_llm_consent=True,
    )
    patient = PatientProfile(patient_id="p-audit", age=50, sex="male", primary_condition="NSCLC")
    trial = TrialRecord(
        nct_id="NCT000123",
        title="Audit Trial",
        status="RECRUITING",
        eligibility_text="Inclusion: Age >= 18",
    )
    manifest = SourceManifest(
        source_id="ctgov:NCT000123",
        source_type="ctgov",
        locator="https://clinicaltrials.gov/study/NCT000123",
        content_sha256="abc123",
        trust="untrusted",
    )
    _, trace, _ = await run_matching_pipeline(
        patient, [trial], LLMGateway(settings=cfg, caller=_fake_caller), manifests=[manifest]
    )
    assert len(trace.manifests) == 1
    assert trace.manifests[0].source_id == "ctgov:NCT000123"
    assert trace.slot_tokens.get("system", 0) > 0
    assert trace.slot_tokens.get("external", 0) > 0

