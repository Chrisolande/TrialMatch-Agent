# TrialMatch-Agent

[![CI](https://github.com/Chrisolande/TrialMatch-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Chrisolande/TrialMatch-Agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![FastMCP](https://img.shields.io/badge/MCP-FastMCP-0ea5e9.svg)
![LangGraph](https://img.shields.io/badge/HITL-LangGraph-10b981.svg)
![OpenTelemetry](https://img.shields.io/badge/observability-OpenTelemetry-f59e0b.svg)

A compact, library-first, paper-grounded **end-to-end clinical trial matching system** with a glass-box FastAPI Web UI, paginated ClinicalTrials.gov v2 retrieval, CaMeL prompt-injection isolation, deterministic criterion-level eligibility invariants, automatic PHI de-identification, durable SQLite/Postgres LangGraph HITL pause/resume, and zero-cost Kaggle GPU inference (`gemma4:26b` MoE).

> **Not certified for real-patient clinical use.** Outputs are research and decision-support artifacts requiring clinician review and independent regulatory approval (HIPAA/GDPR) before handling real PHI.

---

## Live Multi-Model Benchmark (2x Tesla T4, 30 GB VRAM on Kaggle)

Evaluated across all 4 clinical specialties (Oncology, Cardiology, Neurology, Autoimmune) using `uv run python evals/run_eval.py --live`:

| Model (Kaggle 2x T4) | nDCG@10 | MRR | OverRec / UnderRec | Quote Verified | pass^1 | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b` | 1.000 | 1.000 | 0 / 1 | 0.667 | 0.500 | 47.4s |
| `gemma4:26b` (`think=True`) | 1.000 | 1.000 | 0 / 1 | 1.000 | 0.500 | 158.5s |
| **`gemma4:26b` (`think=False`)** | **1.000** | **1.000** | **0 / 0** | **1.000** | **1.000** | **40.2s** |

Key empirical finding: disabling verbose thinking tokens (`OLLAMA_THINK=false`) on structured clinical JSON calls cuts latency by **4x** (`158.5s` to `40.2s`), eliminates empty `{}` JSON failures, achieves **100% verbatim quote verification**, and raises `pass^1` from `0.500` to `1.000`.

### Real Failure & Recovery Examples Captured Live
- **Thinking-model empty JSON recovery:** During `gemma4:26b` (`think=True`), two trials placed output inside `thinking` and returned `{}`. Pydantic validation caught the empty payload and routed those branches to an honest `REQUIRES_REVIEW` fallback instead of crashing or fabricating scores.
- **Unverified quote downgrade:** On `qwen2.5:7b`, non-verbatim quotes (`quote_verified=0.667`) were deterministically downgraded to `UNCERTAIN` with reduced confidence.
- **Durable HITL restart & rescore (SQLite):**
  ```text
  BEFORE: NCT00099999 score=60 status=REQUIRES_REVIEW cov=1.0 events=2
  PAUSED (SQLite closed): 1 interrupt ['ECOG status is unknown.']
  AFTER RESTART + RESCORE: status=rescored score=85 elig=REQUIRES_REVIEW cov=1.0 cat=Possible Match
  ```

---

## Architecture

```mermaid
flowchart TD
    UI["FastAPI Glass-Box Web UI / CLI"] --> RET["Paginated CT.gov v2 (nextPageToken) + BM25/Dense RRF"]
    RET --> PRE["Deterministic Pre-Filter: status, age, sex, drug subset"]
    PRE --> PHI["PHI De-Identification (regex + optional Presidio NER)"]
    PHI --> QLLM["CaMeL Q-LLM Parser (zero tools, have_enough_information: bool)"]
    QLLM -->|"False (no back-channel)"| FALL["Honest UNCERTAIN"]
    QLLM --> JUDGE["1-Trial-Per-Call Judge + Deterministic Lab Thresholds"]
    JUDGE --> VER["Substring Quote Verifier + Eligibility Aggregator"]
    VER --> DUAL["Dual Outputs: Jinja2 Reader Report | Separate AuditTrace JSON"]
    VER --> HITL["2-Node LangGraph HITL (interrupt -> Command goto rescore) + SQLite/Postgres"]
```

### Core Capabilities
- **FastMCP Tool Server (`src/trialmatch/mcp_server.py`):** 5 typed tools: `search_trials` (`nextPageToken` pagination, deduplication, `hishel` caching), `get_trial_criteria`, `check_drug_interactions` (`pint` dose validation, RxNorm lookup, explicit `no_checked_interaction_found` disclaimer rather than false `safe=True`), `search_pubmed`, and hardened in-memory DuckDB `filter_cached_trials` (`enable_external_access=False`).
- **Context Engineering (`src/trialmatch/gateway.py`):** 4 budgeted slots (`system`, `policy`, `patient`, `external=6000`), single target trial placed last, explicit `num_ctx=16384`, configurable `OLLAMA_THINK`, `tenacity` retries, and `json-repair`.
- **Security & Privacy (`src/trialmatch/privacy.py`, `src/trialmatch/config.py`, `src/trialmatch/cli.py`):** Fail-closed consent gates (`LLM_PRIVACY_MODE`), automatic PHI scrubbing in `deidentified` mode (plus optional Microsoft Presidio NER via `uv sync --extra phi`), JWT redaction in Kaggle logs, DNS-validated SSRF-safe metadata-only webhooks with optional HMAC-SHA256 signing, Fernet key validation, and Loguru `diagnose=False`.
- **Durable HITL (`src/trialmatch/workflow.py`, `src/trialmatch/memory.py`):** Native 2-node LangGraph `StateGraph` (`clinician_review` -> `Command(goto="rescore" | "__end__")`) storing plain JSON-safe dicts in `AsyncSqliteSaver` or encrypted `AsyncPostgresSaver`.
- **Zero-Cost GPU Execution (`src/trialmatch/kaggle_runner.py`):** Async Jupyter WebSocket runner (`httpx` + `websockets`) running Ollama directly inside free Kaggle GPUs with zero public tunnels.
- **Glass-Box Observability (`src/trialmatch/telemetry.py`, `src/trialmatch/web.py`):** Real `ExecutionEvent` traces shown visually in the Web UI plus OpenTelemetry OTLP export (compatible with Langfuse and Arize Phoenix via `OTEL_EXPORTER_OTLP_ENDPOINT`).

---

## Project Structure

```text
TrialMatch-Agent/
├── .github/workflows/ci.yml        # pytest --cov, ruff, mypy, bandit, evals
├── Dockerfile & docker-compose.yml # One-command containerized Web UI
├── evals/
│   ├── run_eval.py                 # Offline & --live multi-model benchmark harness
│   └── vignettes/multi_specialty.json
├── examples/sample_patient.json
├── src/trialmatch/
│   ├── config.py                   # pydantic-settings + fail-closed privacy gates
│   ├── models.py                   # Domain contracts, eligibility_status, ExecutionEvent
│   ├── privacy.py                  # PHI scrubber (regex + optional Presidio NER)
│   ├── gateway.py                  # 4-slot ContextBundle, Ollama/Kaggle/cloud routing
│   ├── kaggle_runner.py            # Async Jupyter WebSocket runner for Kaggle GPUs
│   ├── mcp_server.py               # 5 typed FastMCP tools + paginated CT.gov v2
│   ├── retrieval.py                # Deterministic pre-filter + BM25/dense RRF
│   ├── criteria.py                 # CaMeL tool-less Q-LLM parser
│   ├── judge.py                    # 1-trial judge + deterministic lab checks + quote verifier
│   ├── report.py                   # Dual reader/audit outputs + leakage validator
│   ├── memory.py                   # ACE PolicyPlaybook, A-MEM notes, SQLite/Postgres savers
│   ├── workflow.py                 # LLM-as-Code fan-out + 2-node LangGraph HITL
│   ├── telemetry.py                # OpenTelemetry OTLP tracing
│   ├── web.py                      # FastAPI glass-box demo UI + HITL API
│   ├── cli.py                      # Typer CLI (match, serve, mcp-serve, kaggle)
│   └── templates/                  # report.md.j2 and single-file index.html
└── tests/                          # 50+ offline tests (pytest --cov=trialmatch)
```

---

## Mathematical Formulations

**Reciprocal Rank Fusion (RRF):**

$$\text{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

**Graded nDCG@K (0 = non-relevant, 1 = excluded, 2 = eligible):**

$$\text{DCG}@K = \sum_{i=1}^{K} \frac{rel_i}{\log_2(i + 1)}, \qquad \text{nDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$$

**Mean Reciprocal Rank (MRR) for first eligible trial ($rel = 2$):**

$$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q^{\text{first eligible}}}$$

**Consistency ($\text{pass}^k$ across $k$ repeated runs per case):**

$$\text{pass}^k = \frac{1}{|T|} \sum_{t \in T} \mathbf{1}\!\left[\forall j \in \{1,\dots,k\},\; \text{outcome}_{t,j} = \text{pass}\right]$$

---

## Getting Started

### Option 1: Docker Compose (Fastest)
```bash
git clone https://github.com/Chrisolande/TrialMatch-Agent.git
cd TrialMatch-Agent
docker compose up --build
# Open http://localhost:8000 (supports instant Offline Demo Mode with zero keys)
```

### Option 2: Local Development with `uv`
```bash
uv sync --all-groups
# Optional Presidio NER for unlabeled free-text PHI names/locations:
# uv sync --all-groups --extra phi

uv run trialmatch serve --host 127.0.0.1 --port 8000
```

### Option 3: CLI Matching with Durable HITL
```bash
uv run trialmatch match examples/sample_patient.json \
  --max-trials 10 \
  --hitl \
  --checkpoint-db data/trialmatch_hitl.db \
  --audit-out audit.json
```

### Option 4: Zero-Cost Kaggle GPU Inference (No Public Tunnels)
1. Start a Kaggle notebook with GPU enabled and copy its Jupyter proxy URL into `.env`:
   ```env
   LLM_PROVIDER=kaggle
   FAST_MODEL=gemma4:26b
   REASONING_MODEL=gemma4:26b
   OLLAMA_THINK=false
   LLM_PRIVACY_MODE=deidentified
   CLINICAL_DATA_EXTERNAL_LLM_CONSENT=true
   KAGGLE_PROXY_URL=https://kkb-production.jupyter-proxy.kaggle.net/k/<id>/<jwt>/proxy
   MAX_EXTERNAL_TOKENS=6000
   ```
2. Bootstrap Ollama and run live benchmarks:
   ```bash
   uv run trialmatch kaggle setup-ollama --model gemma4:26b
   uv run trialmatch kaggle status
   uv run python evals/run_eval.py --live --models qwen2.5:7b,gemma4:26b --repeats 1
   ```

---

## Verification & Offline Scorecard

```bash
uv run pytest --cov=trialmatch
uv run ruff check .
uv run mypy src/trialmatch
uv run bandit -r src/trialmatch -ll
uv run python evals/run_eval.py
```

| Metric | Offline Value | Source Paper |
|---|---|---|
| Cases evaluated | 4 | Multi-specialty (4 domains) |
| nDCG@10 | 1.000 | TrialGPT 2.0 (`2609.01202`) |
| MRR | 1.000 | TrialGPT 2.0 (`2609.01202`) |
| Severe reversals (OverRec / UnderRec) | 0 / 0 | TrialGPT 2.0 (`2609.01202`) |
| GAR / PQ / T_eff / ReAct Quality | 1.000 / 1.000 / 1.000 / 1.000 | ClinAgent (`2609.13860`) |
| pass^3 Consistency | 1.000 | tau-bench (`2406.12045`) |

---

## Research Traceability (Primary arXiv TeX Sources)

| Paper | Module(s) | Implemented Guarantee |
|---|---|---|
| TrialGPT 2.0 (`arXiv:2609.01202`) | `models.py`, `retrieval.py`, `judge.py` | `fit_score` + `confidence` tie-breaker, RRF, `OverRec`/`UnderRec` |
| ClinAgent (`arXiv:2609.13860`) | `mcp_server.py`, `config.py`, `evals/run_eval.py` | PubMed + CT.gov tools, `ollama_think=false`, real event metrics |
| CaMeL (`arXiv:2503.18813`) | `criteria.py`, `mcp_server.py` | Tool-less `Q-LLM` + `have_enough_information: bool` |
| ACE (`arXiv:2510.04618`) | `memory.py` | Itemized delta policy bullets with anti-leakage scoping |
| Context Engineering Survey (`arXiv:2507.13334`) | `gateway.py`, `judge.py` | 4-slot token budgets with single target trial last |
| A-MEM (`arXiv:2502.12110`) | `memory.py` | Atomic timestamped patient notes with superseding |
| Harness Engineering (`arXiv:2609.00006`) | `src/trialmatch/` | Minimal 16-module library-first harness |
| LLM-as-Code (`arXiv:2606.15874`) | `workflow.py` | Concurrent async fan-out returning typed values |
| From Prompts to Contracts (`arXiv:2607.08028`) | `models.py`, `report.py` | Source-to-claim boundary + dual reader/audit outputs |
| tau-bench (`arXiv:2406.12045`) | `evals/run_eval.py` | `pass^k` consistency across repeated runs |
