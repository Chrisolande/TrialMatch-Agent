"""Offline-runnable eval harness implementing TrialGPT 2.0, ClinAgent, and tau-bench metrics."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

from trialmatch.config import Settings
from trialmatch.gateway import LLMGateway
from trialmatch.models import PatientProfile, TrialRecord
from trialmatch.workflow import run_matching_pipeline

VIGNETTES_PATH = Path(__file__).resolve().parent / "vignettes" / "multi_specialty.json"


def compute_ndcg_at_k(ranked_ids: list[str], labels: dict[str, int], k: int = 10) -> float:
    """TrialGPT 2.0 graded nDCG@K (0=non-relevant, 1=excluded, 2=eligible)."""
    dcg = sum(
        labels.get(tid, 0) / math.log2(rank + 1)
        for rank, tid in enumerate(ranked_ids[:k], start=1)
    )
    ideal_labels = sorted(labels.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_labels, start=1))
    return 0.0 if idcg == 0.0 else dcg / idcg


def compute_mrr(ranked_ids: list[str], labels: dict[str, int]) -> float:
    """Reciprocal rank of first eligible (grade == 2) trial."""
    for rank, tid in enumerate(ranked_ids, start=1):
        if labels.get(tid, 0) == 2:
            return 1.0 / rank
    return 0.0


def compute_reversals(
    predicted_categories: dict[str, str],
    expected_categories: dict[str, str],
) -> tuple[int, int]:
    """TrialGPT 2.0 severe reversals: (OverRec, UnderRec)."""
    over_rec = sum(
        1
        for tid, pred in predicted_categories.items()
        if pred == "Highly Recommended" and expected_categories.get(tid) == "Low Fit"
    )
    under_rec = sum(
        1
        for tid, pred in predicted_categories.items()
        if pred == "Low Fit" and expected_categories.get(tid) == "Highly Recommended"
    )
    return over_rec, under_rec


def compute_clinagent_metrics(
    action_traces: list[list[tuple[bool, bool, bool]]],
    goals_achieved: list[bool],
) -> dict[str, float]:
    """ClinAgent (2609.13860): GAR, PQ (credits recovery), T_eff (first-attempt), ReAct Quality.

    Each action tuple is (succeeded_first_try, redundant, recovered_by_replan).
    """
    gar = sum(1 for g in goals_achieved if g) / len(goals_achieved) if goals_achieved else 0.0
    pqs: list[float] = []
    teffs: list[float] = []
    for actions in action_traces:
        if not actions:
            continue
        pq_hits = sum(
            1 for ok, redundant, replanned in actions if (ok and not redundant) or (not ok and replanned)
        )
        teff_hits = sum(1 for ok, _, _ in actions if ok)
        pqs.append(pq_hits / len(actions))
        teffs.append(teff_hits / len(actions))
    pq = sum(pqs) / len(pqs) if pqs else 0.0
    teff = sum(teffs) / len(teffs) if teffs else 0.0
    return {
        "GAR": round(gar, 3),
        "PQ": round(pq, 3),
        "T_eff": round(teff, 3),
        "ReAct_Quality": round((pq + teff) / 2.0, 3),
    }


def compute_pass_k(trial_outcomes: list[list[bool]], k: int = 3) -> float:
    """tau-bench (2406.12045) pass^k consistency across repeated runs per task."""
    if not trial_outcomes:
        return 0.0
    consistent = sum(1 for runs in trial_outcomes if len(runs) >= k and all(runs[:k]))
    return round(consistent / len(trial_outcomes), 3)


def deterministic_eval_caller() -> Any:
    """Zero-cost deterministic mock LLM matching biomarker overlap cleanly."""

    async def caller(messages: list[dict[str, str]], model: str) -> str:
        sys_msg = messages[0]["content"]
        user_msg = messages[1]["content"]
        if "quarantined data parser" in sys_msg:
            return json.dumps(
                {
                    "have_enough_information": True,
                    "inclusion": [{"text": "biomarker match", "category": "biomarker"}],
                    "exclusion": [],
                }
            )
        p_part, _, t_part = user_msg.partition("<untrusted_data>")
        p_low, t_low = p_part.lower(), t_part.lower()
        markers = (
            "ct1c",
            "left ventricular ejection fraction",
            "no prior surgery",
            "2021 eular",
            "kras g12c",
            "lvef 30%",
            "mgmt methylated",
            "anti-ccp positive",
        )
        matched = [m for m in markers if m in p_low and m in t_low]
        if matched:
            quote = matched[0]
            return json.dumps(
                {
                    "fit_score": 94,
                    "confidence": 0.9,
                    "eligible_reasons": [f"Matched {quote}"],
                    "rationale": f"Verified overlap on {quote}.",
                    "claims": [
                        {
                            "criterion_text": quote,
                            "criterion_type": "inclusion",
                            "is_hard_exclusion": False,
                            "status": "MEETS",
                            "patient_quote": quote,
                            "protocol_quote": quote,
                        }
                    ],
                }
            )
        return json.dumps(
            {
                "fit_score": 45,
                "confidence": 0.6,
                "ineligible_reasons": ["Primary biomarker mismatch"],
                "rationale": "Does not match key biomarker criterion.",
                "claims": [],
            }
        )

    return caller


async def run_eval(
    vignettes_path: Path = VIGNETTES_PATH,
    k_runs: int = 3,
    *,
    live: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """Run offline deterministic or live LLM multi-specialty evaluation and return metrics."""
    cases = json.loads(vignettes_path.read_text(encoding="utf-8"))
    if live:
        cfg = Settings()
        if model:
            cfg = cfg.model_copy(update={"fast_model": model, "reasoning_model": model})
        gw = LLMGateway(settings=cfg)
        model_label = f"{cfg.llm_provider}:{cfg.reasoning_model}"
    else:
        gw = LLMGateway(settings=Settings(llm_provider="ollama"), caller=deterministic_eval_caller())
        model_label = "offline-deterministic"

    t0 = time.perf_counter()
    ndcgs: list[float] = []
    mrrs: list[float] = []
    over_total = 0
    under_total = 0
    total_claims = 0
    verified_claims = 0
    pass_matrix: list[list[bool]] = []
    action_traces: list[list[tuple[bool, bool, bool]]] = []
    goals: list[bool] = []

    for case in cases:
        patient = PatientProfile.model_validate(case["patient"])
        trials = [TrialRecord.model_validate(t) for t in case["trials"]]
        labels: dict[str, int] = case["labels"]
        expected: dict[str, str] = case["expected_categories"]

        run_passes: list[bool] = []
        last_ranked: list[str] = []
        last_preds: dict[str, str] = {}
        last_events: list[tuple[bool, bool, bool]] = []
        for _ in range(k_runs):
            _, trace, fits = await run_matching_pipeline(patient, trials, gw)
            ranked_ids = [f.nct_id for f in fits] + sorted(trace.prefilter_dropped.keys())
            preds: dict[str, str] = {f.nct_id: f.category for f in fits}
            for dropped_id in trace.prefilter_dropped:
                preds[dropped_id] = "Low Fit"
            for fit in fits:
                total_claims += len(fit.claims)
                verified_claims += sum(1 for c in fit.claims if c.quote_verified)
            ok = all(preds.get(tid) == exp for tid, exp in expected.items())
            run_passes.append(ok)
            last_ranked = ranked_ids
            last_preds = preds
            last_events = [(ev.success, False, ev.recovered) for ev in trace.events]

        ndcgs.append(compute_ndcg_at_k(last_ranked, labels, k=10))
        mrrs.append(compute_mrr(last_ranked, labels))
        ov, un = compute_reversals(last_preds, expected)
        over_total += ov
        under_total += un
        pass_matrix.append(run_passes)
        goals.append(all(run_passes))
        action_traces.append(last_events)

    clin = compute_clinagent_metrics(action_traces, goals)
    quote_rate = round(verified_claims / total_claims, 3) if total_claims else 1.0
    return {
        "model": model_label,
        "cases": len(cases),
        "nDCG@10": round(sum(ndcgs) / len(ndcgs), 3) if ndcgs else 0.0,
        "MRR": round(sum(mrrs) / len(mrrs), 3) if mrrs else 0.0,
        "OverRec": over_total,
        "UnderRec": under_total,
        "quote_verified_rate": quote_rate,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pass^3": compute_pass_k(pass_matrix, k=k_runs),
        **clin,
    }


def format_scorecard_markdown(metrics: dict[str, Any]) -> str:
    rows = [
        "| Metric | Value | Source Paper |",
        "|---|---|---|",
        f"| Cases evaluated | {metrics['cases']} | Multi-specialty (4 domains) |",
        f"| nDCG@10 | {metrics['nDCG@10']:.3f} | TrialGPT 2.0 (`2609.01202`) |",
        f"| MRR | {metrics['MRR']:.3f} | TrialGPT 2.0 (`2609.01202`) |",
        f"| Severe reversals (OverRec / UnderRec) | {metrics['OverRec']} / {metrics['UnderRec']} | TrialGPT 2.0 (`2609.01202`) |",
        f"| GAR / PQ / T_eff / ReAct Quality | {metrics['GAR']:.3f} / {metrics['PQ']:.3f} / {metrics['T_eff']:.3f} / {metrics['ReAct_Quality']:.3f} | ClinAgent (`2609.13860`) |",
        f"| pass^3 Consistency | {metrics['pass^3']:.3f} | tau-bench (`2406.12045`) |",
    ]
    return "\n".join(rows)


def format_comparison_markdown(results: list[dict[str, Any]]) -> str:
    """Format multi-model live benchmark results as a compact comparison table."""
    lines = [
        "| Model | nDCG@10 | MRR | OverRec/UnderRec | Quote Verified | pass^k | Elapsed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in results:
        lines.append(
            f"| `{m['model']}` | {m['nDCG@10']:.3f} | {m['MRR']:.3f} | "
            f"{m['OverRec']} / {m['UnderRec']} | {m['quote_verified_rate']:.3f} | "
            f"{m['pass^3']:.3f} | {m['elapsed_s']:.1f}s |"
        )
    return "\n".join(lines)


def run_eval_cli() -> None:
    parser = argparse.ArgumentParser(description="Run TrialMatch v2 evaluation suite.")
    parser.add_argument("--live", action="store_true", help="Benchmark live LLM provider from .env")
    parser.add_argument("--models", type=str, default="", help="Comma-separated model names for --live")
    parser.add_argument("--repeats", type=int, default=None, help="Repeats per case (default: 3 offline, 1 live)")
    args = parser.parse_args()

    if not args.live:
        print(format_scorecard_markdown(asyncio.run(run_eval(k_runs=args.repeats or 3))))
        return

    repeats = args.repeats or 1
    model_list = [m.strip() for m in args.models.split(",") if m.strip()] or [None]
    results = [asyncio.run(run_eval(k_runs=repeats, live=True, model=m)) for m in model_list]
    print(format_comparison_markdown(results))


if __name__ == "__main__":
    run_eval_cli()
