"""Unified configuration and fail-closed privacy/consent gates via pydantic-settings."""

from __future__ import annotations

import functools
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "kaggle", "openai", "anthropic", "deepseek", "google_genai"]
PrivacyMode = Literal["blocked", "deidentified", "full_consent", "local_only"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Model & provider settings
    llm_provider: LLMProvider = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_think: bool = False
    fast_model: str = "llama3.1"
    reasoning_model: str = "llama3.1"
    llm_privacy_mode: PrivacyMode = "local_only"
    clinical_data_external_llm_consent: bool = False
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3

    # Remote Kaggle GPU runner (zero-cost open-source models via Jupyter proxy)
    kaggle_proxy_url: SecretStr = Field(default=SecretStr(""), repr=False)
    kaggle_kernel_id: str = ""
    kaggle_exec_timeout_seconds: float = 180.0

    # Provider secrets
    openai_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    anthropic_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    deepseek_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    google_api_key: SecretStr = Field(default=SecretStr(""), repr=False)

    # Version pinning (TrialGPT 2.0)
    code_version: str = "2.0.0"
    prompt_version: str = "v2.0"
    corpus_snapshot: str = "live"

    # Context engineering slot token budgets (Survey 2507.13334)
    max_system_tokens: int = 1000
    max_policy_tokens: int = 1200
    max_patient_tokens: int = 2000
    max_external_tokens: int = 6000

    # Retrieval & clinical parameters (TrialGPT 2.0)
    ctgov_base_url: str = "https://clinicaltrials.gov/api/v2"
    rxnorm_base_url: str = "https://rxnav.nlm.nih.gov/REST"
    pubmed_base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    hybrid_retrieval_threshold: int = 0
    embedding_model: str = ""
    max_trials_to_judge: int = 15
    lab_staleness_days: int = 28

    # Governance, security & observability
    tenant_id: str = "default-tenant"
    facility_id: str = "default-facility"
    profile_hash_salt: SecretStr = Field(default=SecretStr(""), repr=False)
    db_encryption_key: SecretStr = Field(default=SecretStr(""), repr=False)
    langgraph_aes_key: SecretStr = Field(default=SecretStr(""), repr=False)
    checkpoint_db: str = ""
    mcp_bearer_token: SecretStr = Field(default=SecretStr(""), repr=False)
    webhook_allowed_hosts: str = ""
    webhook_signing_secret: SecretStr = Field(default=SecretStr(""), repr=False)
    otel_exporter_otlp_endpoint: str = ""
    log_level: str = "INFO"

    def is_local_provider(self) -> bool:
        return self.llm_provider == "ollama"

    def assert_tenant_configured(self) -> tuple[str, str]:
        tenant, facility = self.tenant_id.strip(), self.facility_id.strip()
        if not tenant or not facility or tenant == "default-tenant" or facility == "default-facility":
            raise RuntimeError(
                "TENANT_ID and FACILITY_ID must be explicitly set to non-default values."
            )
        return tenant, facility

    def assert_llm_allowed(self, *, contains_phi: bool, node_name: str = "") -> None:
        """Fail-closed enforcement of LLM_PRIVACY_MODE and external consent."""
        if not contains_phi or self.is_local_provider():
            return
        ctx = f" ({node_name})" if node_name else ""
        if self.llm_privacy_mode == "blocked":
            raise RuntimeError(f"LLM_PRIVACY_MODE=blocked forbids external PHI calls{ctx}.")
        if self.llm_privacy_mode == "local_only":
            raise RuntimeError(f"LLM_PRIVACY_MODE=local_only forbids external providers{ctx}.")
        if not self.clinical_data_external_llm_consent:
            raise RuntimeError(
                f"CLINICAL_DATA_EXTERNAL_LLM_CONSENT=true required for external PHI calls{ctx}."
            )


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
