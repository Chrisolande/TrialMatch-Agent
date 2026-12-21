"""Phase 0 tests: fail-closed privacy/consent, budgeted slots, TrialGPT 2.0 invariants, json-repair."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel

from trialmatch.config import Settings
from trialmatch.gateway import ContextBundle, LLMGateway
from trialmatch.models import LabValue, SourceBackedClaim, TrialFit


def test_privacy_gate_blocks_external_without_consent() -> None:
    s = Settings(
        llm_provider="openai",
        llm_privacy_mode="full_consent",
        clinical_data_external_llm_consent=False,
    )
    with pytest.raises(RuntimeError, match="CLINICAL_DATA_EXTERNAL_LLM_CONSENT=true"):
        s.assert_llm_allowed(contains_phi=True, node_name="judge")


def test_privacy_gate_blocks_local_only_and_blocked_modes() -> None:
    for mode in ("blocked", "local_only"):
        s = Settings(
            llm_provider="deepseek",
            llm_privacy_mode=mode,  # type: ignore[arg-type]
            clinical_data_external_llm_consent=True,
        )
        with pytest.raises(RuntimeError, match=f"LLM_PRIVACY_MODE={mode}"):
            s.assert_llm_allowed(contains_phi=True)


def test_privacy_gate_allows_local_ollama_and_non_phi() -> None:
    local = Settings(llm_provider="ollama", llm_privacy_mode="local_only")
    local.assert_llm_allowed(contains_phi=True)

    ext = Settings(llm_provider="openai", llm_privacy_mode="blocked")
    ext.assert_llm_allowed(contains_phi=False)


def test_trial_fit_enforces_trialgpt2_thresholds_and_hard_exclusion_cap() -> None:
    high = TrialFit(nct_id="NCT1", fit_score=95, confidence=0.9)
    assert high.category == "Highly Recommended"

    possible = TrialFit(nct_id="NCT2", fit_score=85, confidence=0.7)
    assert possible.category == "Possible Match"

    low = TrialFit(nct_id="NCT3", fit_score=79, confidence=0.9)
    assert low.category == "Low Fit"

    hard_fail = TrialFit(
        nct_id="NCT4",
        fit_score=98,
        confidence=0.9,
        claims=[
            SourceBackedClaim(
                claim_id="c1",
                trial_id="NCT4",
                criterion_text="No brain mets",
                criterion_type="exclusion",
                is_hard_exclusion=True,
                status="FAILS",
            )
        ],
    )
    assert hard_fail.fit_score <= 20
    assert hard_fail.category == "Low Fit"


def test_lab_staleness_detection() -> None:
    old = LabValue(name="ANC", value=3200, collected_at=datetime.now(UTC) - timedelta(days=45))
    fresh = LabValue(name="ANC", value=3200, collected_at=datetime.now(UTC) - timedelta(days=5))
    assert old.is_stale(max_age_days=28) is True
    assert fresh.is_stale(max_age_days=28) is False


async def test_gateway_enforces_slot_budgets_and_repairs_json() -> None:
    class DemoOut(BaseModel):
        answer: str
        score: int

    attempts = 0

    async def flaky_caller(messages: list[dict[str, str]], model: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("transient")
        # Malformed trailing comma repaired by json-repair
        return '```json\n{"answer": "ok", "score": 91,}\n```'

    gw = LLMGateway(
        settings=Settings(llm_provider="ollama", max_patient_tokens=50),
        caller=flaky_caller,
    )
    bundle = ContextBundle(system="You are a judge.", patient="58yo male NSCLC", external="Age >= 18")
    out = await gw.invoke_structured(bundle, DemoOut, contains_phi=True)
    assert out == DemoOut(answer="ok", score=91)
    assert attempts == 2
    assert bundle.slot_tokens["patient"] > 0

    oversized = ContextBundle(system="ok", patient="x" * 500)
    with pytest.raises(ValueError, match="exceeded budget"):
        await gw.invoke_structured(oversized, DemoOut, contains_phi=True)
