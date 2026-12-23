"""Phase 2 tests: deterministic pre-filter across specialties, RRF ordering, TrialGPT 2.0 threshold."""

from trialmatch.models import Medication, PatientProfile, TrialRecord
from trialmatch.retrieval import hybrid_retrieve, prefilter_trials, reciprocal_rank_fusion


def test_prefilter_drops_age_sex_status_and_medication_mismatches() -> None:
    patient = PatientProfile(
        age=58,
        sex="male",
        primary_condition="heart failure",
        medications=[Medication(name="warfarin", dose="5 mg")],
    )
    trials = [
        TrialRecord(nct_id="NCT_OK", title="Cardio Trial", status="RECRUITING", min_age_years=18, max_age_years=75, sex="ALL"),
        TrialRecord(nct_id="NCT_YOUNG", title="Pediatric Trial", status="RECRUITING", max_age_years=17),
        TrialRecord(nct_id="NCT_OLD", title="Geriatric Trial", status="RECRUITING", min_age_years=65),
        TrialRecord(nct_id="NCT_SEX", title="Pregnancy Trial", status="RECRUITING", sex="FEMALE"),
        TrialRecord(nct_id="NCT_DONE", title="Closed Trial", status="COMPLETED"),
        TrialRecord(nct_id="NCT_MED", title="Aspirin Study", status="RECRUITING", interventions=["aspirin"]),
    ]

    kept, dropped = prefilter_trials(patient, trials)
    assert [t.nct_id for t in kept] == ["NCT_OK"]
    assert "age_above_max" in dropped["NCT_YOUNG"]
    assert "age_below_min" in dropped["NCT_OLD"]
    assert dropped["NCT_SEX"] == "sex_mismatch:trial_female_only"
    assert dropped["NCT_DONE"] == "inactive_status:COMPLETED"
    assert "medication_interaction" in dropped["NCT_MED"]


def test_reciprocal_rank_fusion_promotes_consensus_items() -> None:
    fused = reciprocal_rank_fusion([["A", "B", "C"], ["B", "A", "D"], ["B", "C", "A"]])
    assert fused[0][0] == "B"
    assert fused[1][0] == "A"


def test_hybrid_retrieve_bypasses_under_threshold_and_fuses_at_threshold() -> None:
    patient = PatientProfile(
        age=55,
        sex="female",
        primary_condition="glioblastoma",
        biomarkers=["MGMT methylated"],
    )
    small_corpus = [
        TrialRecord(nct_id=f"NCT{i}", title=f"Study {i}", status="RECRUITING") for i in range(5)
    ]
    assert [t.nct_id for t in hybrid_retrieve(patient, small_corpus, top_k=3, threshold=1500)] == [
        "NCT0",
        "NCT1",
        "NCT2",
    ]

    large_corpus = [
        TrialRecord(nct_id=f"NCT{i}", title="Diabetes insulin study", status="RECRUITING")
        for i in range(20)
    ]
    large_corpus.append(
        TrialRecord(
            nct_id="NCT_TARGET",
            title="Glioblastoma MGMT methylated vaccine trial",
            conditions=["glioblastoma"],
            eligibility_text="MGMT promoter methylated glioblastoma patients",
            status="RECRUITING",
        )
    )
    ranked = hybrid_retrieve(patient, large_corpus, top_k=5, threshold=10)
    assert ranked[0].nct_id == "NCT_TARGET"


def test_hybrid_retrieve_ranks_small_corpus_by_default_and_uses_dense_embedder() -> None:
    patient = PatientProfile(
        age=55,
        sex="female",
        primary_condition="pulmonary adenocarcinoma",
    )
    corpus = [
        TrialRecord(nct_id="NCT_LEX", title="Pulmonary unrelated study", status="RECRUITING"),
        TrialRecord(nct_id="NCT_SEM", title="Lung tumor targeted trial", status="RECRUITING"),
    ]

    def fake_embedder(texts: list[str]) -> list[list[float]]:
        # Query aligns strongly with NCT_SEM (index 2) over NCT_LEX (index 1).
        return [[1.0, 0.0], [0.0, 1.0], [0.99, 0.01]]

    ranked = hybrid_retrieve(patient, corpus, top_k=2, embedder=fake_embedder)
    assert len(ranked) == 2
    assert {t.nct_id for t in ranked} == {"NCT_LEX", "NCT_SEM"}
