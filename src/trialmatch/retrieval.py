"""Deterministic pre-filter and TrialGPT 2.0 hybrid BM25 + dense RRF retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable

import httpx
from rank_bm25 import BM25Okapi

from trialmatch.config import Settings
from trialmatch.models import PatientProfile, TrialRecord

_INACTIVE_STATUSES: frozenset[str] = frozenset(
    {"COMPLETED", "TERMINATED", "WITHDRAWN", "SUSPENDED", "NO_LONGER_AVAILABLE"}
)
_HIGH_RISK_INTERACTIONS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"warfarin", "aspirin"}),
        frozenset({"warfarin", "ibuprofen"}),
        frozenset({"methotrexate", "trimethoprim"}),
        frozenset({"linezolid", "sertraline"}),
    }
)

Embedder = Callable[[list[str]], list[list[float]]]


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 1]


def _patient_query_text(patient: PatientProfile) -> str:
    parts = [
        patient.primary_condition,
        *patient.conditions,
        *patient.biomarkers,
        *(m.name for m in patient.medications),
    ]
    return " ".join(p for p in parts if p).strip()


def _trial_doc_text(trial: TrialRecord) -> str:
    parts = [
        trial.title,
        *trial.conditions,
        *trial.interventions,
        trial.eligibility_text[:1000],
    ]
    return " ".join(p for p in parts if p).strip()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _bow_cosine(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Deterministic zero-dependency cosine similarity fallback when no dense embedder is wired."""
    if not query_tokens or not doc_tokens:
        return 0.0
    qc, dc = Counter(query_tokens), Counter(doc_tokens)
    dot = sum(qc[t] * dc[t] for t in qc.keys() & dc.keys())
    norm_q = math.sqrt(sum(v * v for v in qc.values()))
    norm_d = math.sqrt(sum(v * v for v in dc.values()))
    return dot / (norm_q * norm_d) if norm_q and norm_d else 0.0


def prefilter_trials(
    patient: PatientProfile,
    trials: list[TrialRecord],
    *,
    require_recruiting: bool = True,
) -> tuple[list[TrialRecord], dict[str, str]]:
    """Deterministic EC2Seq2Sql-style structured pre-filter before any LLM judge call."""
    kept: list[TrialRecord] = []
    dropped: dict[str, str] = {}
    patient_meds = {m.name.strip().lower() for m in patient.medications if m.name.strip()}

    for trial in trials:
        status_upper = trial.status.upper()
        if require_recruiting and status_upper in _INACTIVE_STATUSES:
            dropped[trial.nct_id] = f"inactive_status:{status_upper}"
            continue
        if trial.min_age_years is not None and patient.age < trial.min_age_years:
            dropped[trial.nct_id] = f"age_below_min:{patient.age}<{trial.min_age_years}"
            continue
        if trial.max_age_years is not None and patient.age > trial.max_age_years:
            dropped[trial.nct_id] = f"age_above_max:{patient.age}>{trial.max_age_years}"
            continue
        if trial.sex == "MALE" and patient.sex == "female":
            dropped[trial.nct_id] = "sex_mismatch:trial_male_only"
            continue
        if trial.sex == "FEMALE" and patient.sex == "male":
            dropped[trial.nct_id] = "sex_mismatch:trial_female_only"
            continue

        intr_names = {i.strip().lower() for i in trial.interventions if i.strip()}
        unsafe = [
            f"{m}+{i}"
            for m in patient_meds
            for i in intr_names
            if frozenset({m, i}) in _HIGH_RISK_INTERACTIONS
        ]
        if unsafe:
            dropped[trial.nct_id] = f"medication_interaction:{','.join(sorted(unsafe))}"
            continue

        kept.append(trial)

    return kept, dropped


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Merge ranked ID lists using Reciprocal Rank Fusion (TrialGPT 2.0, 2609.01202)."""
    scores: dict[str, float] = {}
    for ranked in rankings:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def build_ollama_embedder(settings: Settings) -> Embedder | None:
    """Build a real dense embedding callable backed by Ollama /api/embed when configured."""
    model = settings.embedding_model.strip()
    if not model or settings.llm_provider != "ollama":
        return None
    url = f"{settings.ollama_base_url.rstrip('/')}/api/embed"

    def _embed(texts: list[str]) -> list[list[float]]:
        resp = httpx.post(
            url,
            json={"model": model, "input": texts},
            timeout=settings.llm_timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list):
            raise RuntimeError("Unexpected Ollama /api/embed response format.")
        return [[float(x) for x in vec] for vec in embeddings]

    return _embed


def hybrid_retrieve(
    patient: PatientProfile,
    corpus: list[TrialRecord],
    *,
    top_k: int = 15,
    threshold: int = 0,
    embedder: Embedder | None = None,
) -> list[TrialRecord]:
    """Rank candidate trials via BM25 + dense (or lexical fallback) RRF whenever pool >= threshold."""
    if not corpus:
        return []
    if len(corpus) == 1 or (threshold > 0 and len(corpus) < threshold):
        return corpus[:top_k]

    query_text = _patient_query_text(patient)
    query_tokens = _tokenize(query_text)
    doc_texts = [_trial_doc_text(t) for t in corpus]
    tokenized_docs = [_tokenize(d) for d in doc_texts]
    ids = [t.nct_id for t in corpus]
    by_id = {t.nct_id: t for t in corpus}

    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = list(bm25.get_scores(query_tokens))
    bm25_rank = [ids[i] for i in sorted(range(len(ids)), key=lambda idx: -bm25_scores[idx])]

    if embedder is not None:
        vectors = embedder([query_text, *doc_texts])
        q_vec, doc_vecs = vectors[0], vectors[1:]
        dense_scores = [_cosine_similarity(q_vec, dv) for dv in doc_vecs]
    else:
        dense_scores = [_bow_cosine(query_tokens, dt) for dt in tokenized_docs]
    dense_rank = [ids[i] for i in sorted(range(len(ids)), key=lambda idx: -dense_scores[idx])]

    fused = reciprocal_rank_fusion([bm25_rank, dense_rank])
    return [by_id[nct_id] for nct_id, _ in fused[:top_k] if nct_id in by_id]
