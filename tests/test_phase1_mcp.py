"""Phase 1 tests: FastMCP in-process client dispatch, respx mocks, pint doses, hardened DuckDB."""

import httpx
import pytest
import respx
from fastmcp import Client

from trialmatch.config import Settings
from trialmatch.mcp_server import (
    check_medications_and_interactions,
    fetch_pubmed_articles,
    fetch_trial_criteria,
    fetch_trials,
    is_valid_dose,
    mcp,
    verify_mcp_bearer_token,
)


async def test_mcp_lists_all_five_tools() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()
    assert {t.name for t in tools} == {
        "search_trials",
        "get_trial_criteria",
        "check_drug_interactions",
        "search_pubmed",
        "filter_cached_trials",
    }


async def test_mcp_filter_cached_trials_duckdb_in_process() -> None:
    sample = [
        {"nct_id": "NCT1", "title": "Trial A", "status": "RECRUITING", "phase": "PHASE3", "fit_score": 92},
        {"nct_id": "NCT2", "title": "Trial B", "status": "RECRUITING", "phase": "PHASE2", "fit_score": 85},
        {"nct_id": "NCT3", "title": "Trial C", "status": "COMPLETED", "phase": "PHASE3", "fit_score": 96},
    ]
    async with Client(mcp) as client:
        res = await client.call_tool(
            "filter_cached_trials",
            {"trials": sample, "phase": "phase3", "status": "RECRUITING", "min_fit_score": 80},
        )
    assert len(res.data) == 1
    assert res.data[0]["nct_id"] == "NCT1"


async def test_mcp_check_drug_interactions_disqualifies_and_validates_doses() -> None:
    assert is_valid_dose("100 IU")
    assert is_valid_dose("2 puffs")
    assert is_valid_dose("500 mg BID")
    assert is_valid_dose("20 mEq")
    assert not is_valid_dose("not-a-dose")

    async with Client(mcp) as client:
        unsafe = await client.call_tool(
            "check_drug_interactions",
            {"medications": [{"name": "warfarin", "dose": "5 mg"}], "interventions": ["aspirin"]},
        )
        bad_dose = await client.call_tool(
            "check_drug_interactions",
            {"medications": [{"name": "metformin", "dose": "xyz"}], "interventions": ["placebo"]},
        )
    assert unsafe.data["disqualify"] is True
    assert bad_dose.data["disqualify"] is True


def test_mcp_bearer_token_fails_closed() -> None:
    with pytest.raises(PermissionError, match="not configured"):
        verify_mcp_bearer_token(None, Settings(mcp_bearer_token=""))  # type: ignore[arg-type]

    cfg = Settings(mcp_bearer_token="top-secret")  # type: ignore[arg-type]
    with pytest.raises(PermissionError, match="Invalid"):
        verify_mcp_bearer_token("wrong", cfg)
    assert verify_mcp_bearer_token("top-secret", cfg) is True


@respx.mock
async def test_ctgov_and_pubmed_and_rxnorm_clients() -> None:
    respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
        return_value=httpx.Response(
            200,
            json={
                "studies": [
                    {
                        "protocolSection": {
                            "identificationModule": {"nctId": "NCT0001", "briefTitle": "KRAS Study"},
                            "statusModule": {"overallStatus": "RECRUITING"},
                            "designModule": {"phases": ["PHASE3"]},
                            "conditionsModule": {"conditions": ["NSCLC"]},
                            "armsInterventionsModule": {"interventions": [{"name": "sotorasib"}]},
                            "eligibilityModule": {
                                "minimumAge": "18 Years",
                                "maximumAge": "80 Years",
                                "sex": "ALL",
                                "eligibilityCriteria": "Inclusion: KRAS G12C mutant.",
                            },
                        }
                    }
                ]
            },
        )
    )
    respx.get("https://clinicaltrials.gov/api/v2/studies/NCT0001").mock(
        return_value=httpx.Response(
            200,
            json={
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT0001", "briefTitle": "KRAS Study"},
                    "eligibilityModule": {"eligibilityCriteria": "Inclusion: Age >= 18."},
                }
            },
        )
    )
    respx.get("https://rxnav.nlm.nih.gov/REST/rxcui.json").mock(
        return_value=httpx.Response(200, json={"idGroup": {"rxnormId": ["11289"]}})
    )
    respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
        return_value=httpx.Response(200, json={"esearchresult": {"idlist": ["12345"]}})
    )
    respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi").mock(
        return_value=httpx.Response(
            200,
            json={
                "result": {
                    "12345": {"title": "KRAS G12C outcomes", "source": "NEJM", "pubdate": "2026"}
                }
            },
        )
    )

    async with httpx.AsyncClient() as client:
        trials, manifest = await fetch_trials("NSCLC", client=client)
        assert len(trials) == 1
        assert trials[0].nct_id == "NCT0001"
        assert trials[0].min_age_years == 18
        assert manifest.trust == "untrusted"

        detail, detail_manifest = await fetch_trial_criteria("NCT0001", client=client)
        assert "Age >= 18" in detail.eligibility_text
        assert detail_manifest.source_type == "ctgov"

        safety = await check_medications_and_interactions(
            [{"name": "warfarin", "dose": "5 mg"}], ["placebo"], client=client
        )
        assert safety.status == "no_checked_interaction_found"
        assert safety.disqualify is False
        assert not hasattr(safety, "safe")
        assert safety.normalized_rxcuis["warfarin"] == "11289"

        articles = await fetch_pubmed_articles("KRAS G12C", client=client)
        assert len(articles) == 1
        assert articles[0].pmid == "12345"


@respx.mock
async def test_fetch_trials_paginates_next_page_token_and_deduplicates() -> None:
    route = respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "studies": [
                        {
                            "protocolSection": {
                                "identificationModule": {"nctId": "NCT001", "briefTitle": "Page 1"}
                            }
                        }
                    ],
                    "nextPageToken": "tok-page-2",
                },
            ),
            httpx.Response(
                200,
                json={
                    "studies": [
                        {
                            "protocolSection": {
                                "identificationModule": {"nctId": "NCT001", "briefTitle": "Dup"}
                            }
                        },
                        {
                            "protocolSection": {
                                "identificationModule": {"nctId": "NCT002", "briefTitle": "Page 2"}
                            }
                        },
                    ]
                },
            ),
        ]
    )
    async with httpx.AsyncClient() as client:
        trials, _ = await fetch_trials("NSCLC", max_pages=3, client=client)
    assert route.call_count == 2
    assert [t.nct_id for t in trials] == ["NCT001", "NCT002"]
