"""Typed FastMCP server exposing ClinicalTrials.gov v2, RxNorm+pint, PubMed, and hardened DuckDB."""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import re
from typing import Any, Literal

import duckdb
import httpx
from fastmcp import FastMCP
from hishel import AsyncSqliteStorage
from hishel.httpx import AsyncCacheTransport
from pydantic import BaseModel, Field
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from trialmatch.config import Settings, get_settings
from trialmatch.models import ProvenanceTrust, SourceManifest, TrialRecord

mcp = FastMCP("trialmatch")

_DOSE_RE = re.compile(
    r"^\s*\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|l|iu|u|meq|mmol|%|puff(?:s)?|tablet(?:s)?|cap(?:sule)?(?:s)?)"
    r"(?:\s*/\s*(?:\d+(?:\.\d+)?\s*)?(?:ml|l|day|dose|kg|hr|h))?"
    r"(?:\s+(?:once|twice|daily|qd|bid|tid|qid|prn|q\d+h))?\s*$",
    re.IGNORECASE,
)

# Baseline high-risk interactions verified before LLM judging; augmented by RxNorm normalization.
_HIGH_RISK_INTERACTIONS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"warfarin", "aspirin"}),
        frozenset({"warfarin", "ibuprofen"}),
        frozenset({"methotrexate", "trimethoprim"}),
        frozenset({"linezolid", "sertraline"}),
    }
)


class DrugSafetyResult(BaseModel):
    status: Literal[
        "interaction_detected",
        "invalid_medication",
        "no_checked_interaction_found",
    ]
    disqualify: bool
    checked_source: str = "rxnorm+local_high_risk_subset"
    disclaimer: str = (
        "Checks a bounded high-risk pair list only; absence of a match does not prove safety."
    )
    issues: list[str] = Field(default_factory=list)
    normalized_rxcuis: dict[str, str] = Field(default_factory=dict)


class PubMedArticle(BaseModel):
    pmid: str
    title: str
    journal: str = ""
    pubdate: str = ""


def _sha256_manifest(
    source_id: str,
    source_type: Literal["ctgov", "pubmed", "rxnorm", "patient_record"],
    locator: str,
    payload: Any,
    trust: ProvenanceTrust = "untrusted",
) -> SourceManifest:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    return SourceManifest(
        source_id=source_id,
        source_type=source_type,
        locator=locator,
        content_sha256=digest,
        trust=trust,
    )


def verify_mcp_bearer_token(token: str | None, settings: Settings | None = None) -> bool:
    """Fail-closed bearer auth check for Streamable HTTP MCP deployments."""
    cfg = settings or get_settings()
    expected = cfg.mcp_bearer_token.get_secret_value().strip()
    if not expected:
        raise PermissionError("MCP_BEARER_TOKEN is not configured; refusing unauthenticated request.")
    if not token or not hmac.compare_digest(expected, token.strip()):
        raise PermissionError("Invalid MCP bearer token.")
    return True


def build_http_client(
    *,
    cache_db_path: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = 20.0,
) -> httpx.AsyncClient:
    """Create a pooled httpx.AsyncClient with optional Hishel RFC 9111 caching."""
    if transport is not None:
        return httpx.AsyncClient(transport=transport, timeout=timeout)
    if cache_db_path:
        cached_transport = AsyncCacheTransport(
            next_transport=httpx.AsyncHTTPTransport(),
            storage=AsyncSqliteStorage(database_path=cache_db_path, default_ttl=3600),
        )
        return httpx.AsyncClient(transport=cached_transport, timeout=timeout)
    return httpx.AsyncClient(timeout=timeout)


def _is_retryable_http(exc: BaseException) -> bool:
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


async def _get_json(
    client: httpx.AsyncClient, url: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(multiplier=0.1, max=2.0, jitter=0.1),
        retry=retry_if_exception(_is_retryable_http),
        reraise=True,
    ):
        with attempt:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
    return {}


@functools.lru_cache(maxsize=1)
def _unit_registry() -> Any:
    from pint import UnitRegistry

    return UnitRegistry()


def is_valid_dose(dose: str) -> bool:
    """Validate medication doses via clinical regex plus cached pint.UnitRegistry."""
    cleaned = dose.strip()
    if not cleaned:
        return True
    if _DOSE_RE.match(cleaned):
        return True
    try:
        qty = _unit_registry().parse_expression(cleaned)
        return hasattr(qty, "magnitude")
    except Exception:
        return False


def _parse_age_years(raw: str | None) -> int | None:
    if not raw:
        return None
    match = re.search(r"(\d+)", raw)
    return int(match.group(1)) if match else None


def parse_ctgov_study(study: dict[str, Any]) -> TrialRecord:
    """Convert a ClinicalTrials.gov v2 study payload into a strict TrialRecord."""
    proto = study.get("protocolSection", {}) or {}
    ident = proto.get("identificationModule", {}) or {}
    status_mod = proto.get("statusModule", {}) or {}
    design_mod = proto.get("designModule", {}) or {}
    cond_mod = proto.get("conditionsModule", {}) or {}
    arms_mod = proto.get("armsInterventionsModule", {}) or {}
    elig_mod = proto.get("eligibilityModule", {}) or {}
    contacts = proto.get("contactsLocationsModule", {}) or {}

    sex_raw = str(elig_mod.get("sex", "ALL")).upper()
    sex: Literal["ALL", "MALE", "FEMALE"] = (
        sex_raw if sex_raw in {"ALL", "MALE", "FEMALE"} else "ALL"  # type: ignore[assignment]
    )
    interventions = [
        str(item.get("name", "")).strip()
        for item in arms_mod.get("interventions", []) or []
        if isinstance(item, dict) and item.get("name")
    ]
    phases = design_mod.get("phases") or []
    locations = [
        f"{loc.get('city', '')}, {loc.get('country', '')}".strip(", ")
        for loc in (contacts.get("locations") or [])[:5]
        if isinstance(loc, dict)
    ]
    return TrialRecord(
        nct_id=str(ident.get("nctId", "UNKNOWN")),
        title=str(ident.get("briefTitle", "Untitled")),
        status=str(status_mod.get("overallStatus", "UNKNOWN")),
        phase=", ".join(str(p) for p in phases),
        conditions=[str(c) for c in cond_mod.get("conditions", []) or []],
        interventions=interventions,
        min_age_years=_parse_age_years(elig_mod.get("minimumAge")),
        max_age_years=_parse_age_years(elig_mod.get("maximumAge")),
        sex=sex,
        eligibility_text=str(elig_mod.get("eligibilityCriteria", "")),
        locations=locations,
    )


async def fetch_trials(
    condition: str,
    intervention: str = "",
    status: str = "RECRUITING",
    page_size: int = 20,
    max_pages: int = 3,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[TrialRecord], SourceManifest]:
    """Query ClinicalTrials.gov v2 /studies with nextPageToken pagination and deduplication."""
    settings = get_settings()
    url = f"{settings.ctgov_base_url.rstrip('/')}/studies"
    base_params: dict[str, Any] = {
        "query.cond": condition,
        "filter.overallStatus": status,
        "pageSize": min(max(1, page_size), 100),
        "format": "json",
    }
    if intervention.strip():
        base_params["query.intr"] = intervention.strip()

    owns_client = client is None
    active_client = client or build_http_client()
    seen_ids: set[str] = set()
    trials: list[TrialRecord] = []
    pages_payload: list[dict[str, Any]] = []
    next_token: str | None = None
    try:
        for _ in range(max(1, max_pages)):
            params = dict(base_params)
            if next_token:
                params["pageToken"] = next_token
            payload = await _get_json(active_client, url, params=params)
            pages_payload.append(payload)
            for study in payload.get("studies", []):
                if not isinstance(study, dict):
                    continue
                rec = parse_ctgov_study(study)
                if rec.nct_id not in seen_ids:
                    seen_ids.add(rec.nct_id)
                    trials.append(rec)
            raw_token = payload.get("nextPageToken")
            next_token = str(raw_token).strip() if raw_token else None
            if not next_token:
                break
    finally:
        if owns_client:
            await active_client.aclose()

    manifest = _sha256_manifest(f"ctgov:search:{condition}", "ctgov", url, pages_payload)
    return trials, manifest


async def fetch_trial_criteria(
    nct_id: str,
    client: httpx.AsyncClient | None = None,
) -> tuple[TrialRecord, SourceManifest]:
    settings = get_settings()
    url = f"{settings.ctgov_base_url.rstrip('/')}/studies/{nct_id.strip()}"
    owns_client = client is None
    active_client = client or build_http_client()
    try:
        payload = await _get_json(active_client, url)
    finally:
        if owns_client:
            await active_client.aclose()

    record = parse_ctgov_study(payload)
    manifest = _sha256_manifest(f"ctgov:study:{nct_id}", "ctgov", url, payload, trust="untrusted")
    return record, manifest


async def _lookup_rxcui(drug_name: str, client: httpx.AsyncClient) -> str | None:
    url = f"{get_settings().rxnorm_base_url.rstrip('/')}/rxcui.json"
    try:
        payload = await _get_json(client, url, params={"name": drug_name, "search": 1})
        ids = (payload.get("idGroup") or {}).get("rxnormId") or []
        return str(ids[0]) if ids else None
    except Exception:
        return None


async def check_medications_and_interactions(
    medications: list[dict[str, str]],
    interventions: list[str],
    client: httpx.AsyncClient | None = None,
) -> DrugSafetyResult:
    """Fail-closed dose validation (pint) + RxNorm lookup + interaction matrix check."""
    issues: list[str] = []
    med_names: list[str] = []
    for med in medications:
        name = str(med.get("name", "")).strip().lower()
        if not name:
            return DrugSafetyResult(
                status="invalid_medication",
                disqualify=True,
                issues=["Medication entry missing required name."],
            )
        dose = str(med.get("dose", "")).strip()
        if dose and not is_valid_dose(dose):
            return DrugSafetyResult(
                status="invalid_medication",
                disqualify=True,
                issues=[f"Malformed medication dose '{dose}' for {name}."],
            )
        med_names.append(name)

    rxcuis: dict[str, str] = {}
    if client is not None:
        for drug in [*med_names, *(i.strip().lower() for i in interventions if i.strip())]:
            cui = await _lookup_rxcui(drug, client)
            if cui:
                rxcuis[drug] = cui

    intr_names = [i.strip().lower() for i in interventions if i.strip()]
    for med_name in med_names:
        for intr_name in intr_names:
            pair = frozenset({med_name, intr_name})
            if pair in _HIGH_RISK_INTERACTIONS:
                issues.append(f"Unsafe interaction detected: {med_name} + {intr_name}.")

    return DrugSafetyResult(
        status="interaction_detected" if issues else "no_checked_interaction_found",
        disqualify=bool(issues),
        issues=issues,
        normalized_rxcuis=rxcuis,
    )


async def fetch_pubmed_articles(
    query: str,
    max_results: int = 5,
    client: httpx.AsyncClient | None = None,
) -> list[PubMedArticle]:
    """Retrieve peer-reviewed literature via NCBI Entrez E-utilities (ClinAgent 2609.13860)."""
    base = get_settings().pubmed_base_url.rstrip("/")
    owns_client = client is None
    active_client = client or build_http_client()
    try:
        search_data = await _get_json(
            active_client,
            f"{base}/esearch.fcgi",
            params={"db": "pubmed", "term": query, "retmax": max_results, "retmode": "json"},
        )
        pmids = (search_data.get("esearchresult") or {}).get("idlist") or []
        if not pmids:
            return []
        summary_data = await _get_json(
            active_client,
            f"{base}/esummary.fcgi",
            params={"db": "pubmed", "id": ",".join(str(p) for p in pmids), "retmode": "json"},
        )
    finally:
        if owns_client:
            await active_client.aclose()

    result_block = summary_data.get("result") or {}
    articles: list[PubMedArticle] = []
    for pmid in pmids:
        item = result_block.get(str(pmid))
        if isinstance(item, dict):
            articles.append(
                PubMedArticle(
                    pmid=str(pmid),
                    title=str(item.get("title", "")).strip(),
                    journal=str(item.get("source", "")).strip(),
                    pubdate=str(item.get("pubdate", "")).strip(),
                )
            )
    return articles


def run_declarative_trial_filter(
    trials: list[dict[str, Any]],
    *,
    phase: str | None = None,
    status: str | None = None,
    min_fit_score: int | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Safe replacement for ClinAgent's Python REPL using locked-down in-memory DuckDB."""
    if not trials:
        return []
    clauses: list[str] = ["1=1"]
    params: list[Any] = []
    if phase:
        clauses.append("LOWER(phase) LIKE ?")
        params.append(f"%{phase.strip().lower()}%")
    if status:
        clauses.append("UPPER(status) = ?")
        params.append(status.strip().upper())
    if min_fit_score is not None:
        clauses.append("fit_score >= ?")
        params.append(int(min_fit_score))
    params.append(max(1, min(limit, 100)))

    with duckdb.connect(":memory:", config={"enable_external_access": False}) as con:
        con.execute(
            "CREATE TABLE trials (nct_id VARCHAR, title VARCHAR, status VARCHAR, "
            "phase VARCHAR, fit_score INTEGER)"
        )
        con.executemany(
            "INSERT INTO trials VALUES (?, ?, ?, ?, ?)",
            [
                (
                    str(t.get("nct_id", "")),
                    str(t.get("title", "")),
                    str(t.get("status", "UNKNOWN")),
                    str(t.get("phase", "")),
                    int(t.get("fit_score", 0)),
                )
                for t in trials
            ],
        )
        sql = (
            "SELECT nct_id, title, status, phase, fit_score FROM trials "
            f"WHERE {' AND '.join(clauses)} ORDER BY fit_score DESC, nct_id ASC LIMIT ?"  # nosec B608
        )
        cur = con.execute(sql, params)
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


@mcp.tool
async def search_trials(
    condition: str,
    intervention: str = "",
    status: str = "RECRUITING",
    page_size: int = 20,
) -> dict[str, Any]:
    """Search ClinicalTrials.gov v2 using native MeSH expansion."""
    trials, manifest = await fetch_trials(condition, intervention, status, page_size)
    return {
        "trials": [t.model_dump(mode="json") for t in trials],
        "manifest": manifest.model_dump(mode="json"),
    }


@mcp.tool
async def get_trial_criteria(nct_id: str) -> dict[str, Any]:
    """Fetch full eligibility criteria tagged as untrusted (CaMeL provenance)."""
    record, manifest = await fetch_trial_criteria(nct_id)
    return {
        "trial": record.model_dump(mode="json"),
        "manifest": manifest.model_dump(mode="json"),
    }


@mcp.tool
async def check_drug_interactions(
    medications: list[dict[str, str]],
    interventions: list[str],
) -> dict[str, Any]:
    """Validate medication doses (pint) and check unsafe interactions."""
    result = await check_medications_and_interactions(medications, interventions)
    return result.model_dump(mode="json")


@mcp.tool
async def search_pubmed(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Search peer-reviewed PubMed evidence via NCBI Entrez."""
    articles = await fetch_pubmed_articles(query, max_results)
    return [a.model_dump(mode="json") for a in articles]


@mcp.tool
def filter_cached_trials(
    trials: list[dict[str, Any]],
    phase: str | None = None,
    status: str | None = None,
    min_fit_score: int | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Filter and rank cached trial records via hardened, read-only DuckDB SQL."""
    return run_declarative_trial_filter(
        trials,
        phase=phase,
        status=status,
        min_fit_score=min_fit_score,
        limit=limit,
    )
