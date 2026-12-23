# TrialMatch v2

A compact, **library-first, paper-grounded clinical trial matching & exploration harness** rebuilt from first principles — cutting ~85% of v1's sprawl while enforcing security, provenance, and evaluation invariants **in code**.

> **Not certified for real-patient clinical use.** Outputs are decision-support artifacts requiring clinician review and independent regulatory/privacy approval (HIPAA/GDPR) before handling real PHI.

---

## Architecture

```mermaid
flowchart TD
    IN["PatientProfile (FHIR-aligned) + ACE PolicyPlaybook"] --> RET["Hybrid Retrieval: CT.gov v2 + BM25/Dense RRF (if pool >= 1,500)"]
    RET --> PRE["Deterministic Pre-Filter: status, age, sex, RxNorm+pint"]
    PRE --> QLLM["CaMeL Q-LLM Parser (zero tools, have_enough_information: bool)"]
    QLLM -->|"False (no free-text back-channel)"| FALL["Honest UNCERTAIN"]
    QLLM --> JUDGE["1-Trial-Per-Call Judge (O(depth) DAG frame, stale lab tags)"]
    JUDGE --> VER["Substring Quote Verifier (unverified -> UNCERTAIN)"]
    VER --> SCORE["TrialGPT 2.0 Scorer: fit_score (0-100) + confidence tie-breaker"]
    SCORE --> DUAL["Dual Outputs: Jinja2 Reader Report | Separate AuditTrace JSON"]
    SCORE --> HITL["LangGraph HITL interrupt() (encrypted checkpointer)"]
    FB["Clinician Feedback (other cases only)"] --> ACE["ACE Delta Bullet -> PolicyPlaybook"]
```

### MCP Tool Server (`src/trialmatch/mcp_server.py`)
Exposes 5 typed **FastMCP** tools (zero unsandboxed Python REPL):
1. `search_trials` — ClinicalTrials.gov v2 `/studies` (server-side MeSH expansion + `hishel` RFC 9111 caching)
2. `get_trial_criteria` — Full protocol + structured `minimumAge`/`maximumAge`/`sex`, tagged `trust="untrusted"`
3. `check_drug_interactions` — `pint` clinical dose parsing + NLM RxNorm normalization + interaction checks
4. `search_pubmed` — NCBI Entrez literature lookup (*ClinAgent*)
5. `filter_cached_trials` — Hardened in-memory **DuckDB** (`enable_external_access=False`) parameterized SQL

---

## Research Traceability (All Read from Primary arXiv TeX Sources)

| Paper | Module(s) | Implemented Guarantee |
|---|---|---|
| **TrialGPT 2.0 & NIH-TrialBench** (`arXiv:2609.01202`) | `models.py`, `retrieval.py`, `judge.py`, `evals/run_eval.py` | `fit_score` (0–100) + `confidence` (0–1 tie-breaker), `>= 1,500` RRF threshold, `local_matching_policy`, version pins, `OverRec`/`UnderRec` metrics |
| **ClinAgent** (`arXiv:2609.13860`) | `mcp_server.py`, `evals/run_eval.py` | PubMed + CT.gov tools, multi-turn declarative filtering (no REPL), `GAR` / `PQ` / `T_eff` / `ReAct Quality` |
| **CaMeL** (`arXiv:2503.18813`) | `criteria.py`, `mcp_server.py` | Dual-LLM quarantine: `Q-LLM` has zero tools and blocks free-text back-channels via `have_enough_information: bool` |
| **ACE** (`arXiv:2510.04618`) | `memory.py` | Itemized `(id, helpful_count, harmful_count, content)` bullets updated via deterministic delta merges (no leakage) |
| **Context Engineering Survey** (`arXiv:2507.13334`) | `gateway.py`, `judge.py` | 4-slot token budgets; static rules first, single target trial last (mitigating lost-in-the-middle) |
| **A-MEM** (`arXiv:2502.12110`) | `memory.py` | Atomic timestamped patient notes with linking and lab superseding |
| **Harness Engineering** (`arXiv:2609.00006`) | All `src/trialmatch/` | Minimal 7-subsystem harness using standard libraries over bloated frameworks |
| **LLM-as-Code** (`arXiv:2606.15874`) | `workflow.py` | Code-owned concurrent async fan-out returning typed `TrialFit` objects (no supervisor LLM) |
| **From Prompts to Contracts** (`arXiv:2607.08028`) | `models.py`, `report.py` | Source-to-claim admission boundary + dual reader/audit outputs with leakage validator |
| **$\tau$-bench** (`arXiv:2406.12045`) | `evals/run_eval.py` | `pass^3` consistency metric across repeated runs |

---

## Security Threat Model
- **Fail-closed consent & privacy:** `Settings.assert_llm_allowed()` blocks external PHI calls unless `LLM_PRIVACY_MODE` allows it *and* `CLINICAL_DATA_EXTERNAL_LLM_CONSENT=true` (local `ollama` bypasses). In `LLM_PRIVACY_MODE=deidentified`, `src/trialmatch/privacy.py` automatically masks direct identifiers (emails, phones, SSNs, MRNs, labeled names, dates, addresses, IPs; plus optional Presidio NER via `uv sync --extra phi`) before any remote call.
- **Prompt-injection isolation:** Untrusted CT.gov text enters only the tool-less `Q-LLM`; unverified quotes are downgraded to `UNCERTAIN` in Python.
- **No unauthenticated proxy / SSRF:** `verify_mcp_bearer_token()` fails closed; `validate_webhook_url()` resolves DNS (`socket.getaddrinfo()`) and rejects private/loopback/metadata IPs; webhooks emit metadata counts only (no report text) with optional HMAC-SHA256 signing.
- **Encrypted persistence & safe logging:** 32-byte Fernet validation, LangGraph `EncryptedSerializer.from_pycryptodome_aes()`, and Loguru `diagnose=False`.

---

## v1 → v2 Comparison

| Metric | Original v1 | TrialMatch v2 |
|---|---:|---:|
| Source LOC | **10,911 LOC** (65+ files) | **1,541 code LOC** (`1,885` total incl. template/docstrings, 13 modules) |
| Hardcoded oncology dictionaries | `medical_synonyms`, `missing_info_catalog`, `eligibility_fallback_rules`, `profile_validator` | **0** (specialty-agnostic + CT.gov MeSH + RxNorm + `pint`) |
| Post-hoc QA / sanitizer sprawl | 6 report files + 3 QA/remediation files | **1 Jinja2 template + `@model_validator` + substring verifier** |
| Local proxy subprocess | `ctgov_proxy.py` + `ctgov_proxy_manager.py` | **Typed FastMCP server** |
| Offline eval scorecard | None (mock unit tests only) | **TrialGPT 2.0 + ClinAgent + `pass^3`** |

---

## Quickstart (Zero Paid LLM Spend)

```bash
uv sync --all-groups
uv run pytest --cov=trialmatch
uv run ruff check .
uv run mypy src/trialmatch
uv run bandit -r src/trialmatch -ll
uv run python evals/run_eval.py
```

### Zero-Cost Local Models on Free Kaggle GPUs (No Public Tunnels)

Run open-source models (e.g., `qwen2.5:7b`, `llama3.1`) on a free Kaggle T4/P100 GPU with zero API keys and zero ngrok/Cloudflare tunnels — inference executes directly inside the Kaggle kernel over the Jupyter WebSocket (`src/trialmatch/kaggle_runner.py`).

1. Open a Kaggle notebook with GPU enabled and copy its Jupyter proxy URL into `.env`:
   ```env
   LLM_PROVIDER=kaggle
   FAST_MODEL=qwen2.5:7b
   REASONING_MODEL=qwen2.5:7b
   KAGGLE_PROXY_URL=https://kkb-production.jupyter-proxy.kaggle.net/k/<id>/<jwt>/proxy
   # Kaggle is remote cloud compute — PHI still requires explicit consent:
   LLM_PRIVACY_MODE=full_consent
   CLINICAL_DATA_EXTERNAL_LLM_CONSENT=true
   ```
2. Bootstrap Ollama and verify GPU status:
   ```bash
   uv run trialmatch kaggle setup-ollama --model qwen2.5:7b
   uv run trialmatch kaggle status
   ```
3. Run matching (or execute ad-hoc kernel commands / file sync via `kaggle exec`, `kaggle push`, `kaggle pull`):
   ```bash
   uv run trialmatch match patient.json
   ```

*(Proxy JWTs are redacted in logs/errors via `redact_proxy_url()` and never hardcoded.)*

### Offline Multi-Specialty Eval Scorecard (4 Domains: Oncology, Cardiology, Neurology, Autoimmune)

| Metric | Value | Source Paper |
|---|---|---|
| Cases evaluated | 4 | Multi-specialty (4 domains) |
| nDCG@10 | 1.000 | TrialGPT 2.0 (`2609.01202`) |
| MRR | 1.000 | TrialGPT 2.0 (`2609.01202`) |
| Severe reversals (OverRec / UnderRec) | 0 / 0 | TrialGPT 2.0 (`2609.01202`) |
| GAR / PQ / T_eff / ReAct Quality | 1.000 / 1.000 / 1.000 / 1.000 | ClinAgent (`2609.13860`) |
| pass^3 Consistency | 1.000 | tau-bench (`2406.12045`) |

*(Computed against the deterministic offline harness backend; swap in any provider via `.env` for live model benchmarking.)*
