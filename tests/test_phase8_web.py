"""Phase 8 tests: FastAPI glass-box Web UI, offline match, and durable SQLite HITL resume."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from trialmatch.web import create_app


def test_web_ui_health_and_presets(tmp_path: Path) -> None:
    app = create_app(checkpoint_db=str(tmp_path / "web_hitl.db"))
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "TrialMatch" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["app"] == "TrialMatch"

    presets = client.get("/api/presets")
    assert presets.status_code == 200
    assert len(presets.json()) >= 4


def test_web_offline_match_and_phi_shield(tmp_path: Path) -> None:
    app = create_app(checkpoint_db=str(tmp_path / "web_hitl.db"))
    client = TestClient(app)

    resp = client.post(
        "/api/match",
        json={
            "offline_demo": True,
            "patient": {
                "patient_id": "web-1",
                "age": 58,
                "sex": "female",
                "primary_condition": "NSCLC",
                "biomarkers": ["KRAS G12C"],
                "clinical_note": "Name: Jane Doe, MRN: 123456, email jane@example.org. ECOG 1.",
            },
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["fits"]
    assert data["audit_trace"]["events"]
    assert data["phi_redactions"]["counts"]["EMAIL"] == 1
    assert data["phi_redactions"]["counts"]["MRN"] == 1
    assert data["phi_redactions"]["counts"]["NAME"] == 1
    assert "content_sha256" not in data["reader_md"]


def test_web_hitl_resume_roundtrip(tmp_path: Path) -> None:
    app = create_app(checkpoint_db=str(tmp_path / "web_hitl.db"))
    client = TestClient(app)

    # Trigger HITL by passing a trial with empty eligibility text (raises NotEnoughInformationError -> missing info).
    match_resp = client.post(
        "/api/match",
        json={
            "offline_demo": True,
            "patient": {
                "patient_id": "web-hitl",
                "age": 54,
                "sex": "female",
                "primary_condition": "NSCLC",
            },
            "custom_trials": [
                {
                    "nct_id": "NCT_EMPTY",
                    "title": "Incomplete Protocol Trial",
                    "status": "RECRUITING",
                    "eligibility_text": "",
                }
            ],
        },
    )
    assert match_resp.status_code == 200, match_resp.text
    first = match_resp.json()
    assert first["hitl_interrupt"] is not None
    thread_id = first["thread_id"]

    resume_resp = client.post(
        "/api/hitl/resume",
        json={"thread_id": thread_id, "approved": True, "note": "ECOG 1 confirmed"},
    )
    assert resume_resp.status_code == 200, resume_resp.text
    second = resume_resp.json()
    assert second["status"] == "rescored"
    assert any("hitl_review:rescored" in w for w in second["audit_trace"]["warnings"])
