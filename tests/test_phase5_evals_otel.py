"""Phase 5 tests: TrialGPT 2.0, ClinAgent, tau-bench eval metrics and OpenTelemetry spans."""

from evals.run_eval import (
    compute_clinagent_metrics,
    compute_mrr,
    compute_ndcg_at_k,
    compute_pass_k,
    compute_reversals,
    format_comparison_markdown,
    format_scorecard_markdown,
    run_eval,
)

from trialmatch.telemetry import configure_telemetry, trace_span


def test_eval_metric_calculations() -> None:
    labels = {"A": 2, "B": 1, "C": 0}
    assert compute_ndcg_at_k(["A", "B", "C"], labels) == 1.0
    assert compute_mrr(["C", "A"], labels) == 0.5
    over, under = compute_reversals(
        {"A": "Low Fit", "C": "Highly Recommended"},
        {"A": "Highly Recommended", "C": "Low Fit"},
    )
    assert (over, under) == (1, 1)

    clin = compute_clinagent_metrics(
        [[(True, False, False), (False, False, True)]],
        [True],
    )
    assert clin["GAR"] == 1.0
    assert clin["PQ"] == 1.0
    assert clin["T_eff"] == 0.5
    assert clin["ReAct_Quality"] == 0.75
    assert compute_pass_k([[True, True, True], [True, False, True]], k=3) == 0.5


async def test_offline_multi_specialty_eval_harness() -> None:
    metrics = await run_eval()
    assert metrics["cases"] == 4
    assert metrics["nDCG@10"] == 1.0
    assert metrics["MRR"] == 1.0
    assert metrics["OverRec"] == 0
    assert metrics["UnderRec"] == 0
    assert metrics["pass^3"] == 1.0
    assert metrics["quote_verified_rate"] == 1.0
    md = format_scorecard_markdown(metrics)
    assert "nDCG@10" in md
    cmp_md = format_comparison_markdown([metrics])
    assert "offline-deterministic" in cmp_md


def test_telemetry_graceful_noop_and_span() -> None:
    assert configure_telemetry(endpoint="") is False
    with trace_span("unit.test", trial_count=2):
        pass
