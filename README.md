# Vivarium

[![CI](https://github.com/athxrva02/vivarium/actions/workflows/ci.yml/badge.svg)](https://github.com/athxrva02/vivarium/actions/workflows/ci.yml)

> *A sealed enclosure where bugs are safely reproduced, bisected, localized, and repaired.*

**Vivarium** is a safe, audited multi-agent bug-repair system that ingests a bug report (HTTP API or GitHub issue webhook), triages and deduplicates it via Postgres `pgvector`, reproduces it deterministically inside a **gVisor (`runsc`) sandbox**, optionally bisects to the introducing commit, localizes the fault with **Ochiai SBFL + bounded `git grep`**, drafts iterative `SEARCH`/`REPLACE` patches with fail-fast repro feedback, validates the patch, and either opens a **human-gated Draft PR** or **escalates** with a calibrated, self-contained report. Targets arbitrary **Python** and **Java** (Maven / Gradle) GitHub repositories.

> Design spec: [`docs/spec.md`](docs/spec.md). Contributor & TDD conventions: [`CLAUDE.md`](CLAUDE.md).

---

## Non-Negotiable Safety Rails

1. **All untrusted execution is gVisor-sandboxed.** Every build, repro script, coverage run, `git bisect`, test suite, and lint check executes in an ephemeral Docker container under `--runtime=runsc` — network disabled by default, all Linux capabilities dropped, read-only rootfs, non-root user, PID/memory/CPU caps. Never falls back to `runc`.
2. **Draft PRs only, human-gated.** `GitHubDraftPRPublisher` hardcodes `draft=True`, creates a dedicated `triage/fix-<issue>` branch via Git Data API, never writes to default/protected branches, never force-pushes, and never merges or closes issues.
3. **Reward-hacking & path-traversal defenses.** Candidate edits (both `SEARCH`/`REPLACE` and unified-diff fallback) are blocked from modifying the reproduction harness (`repro_test.py` / `ReproTest.java`), `.git/*`, or parent-directory traversal paths, and `ValidationAgent` re-materializes the repro script *after* applying the patch.
4. **No false bisection.** Flaky reproductions (`reproduce_rate < 1.0`) never enter bisection; high skip ratios (`skip_ratio > max_skip_ratio`) are marked inconclusive and fall back to SBFL + code-search localization.
5. **No secrets in repo or config.** Credentials (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `GITHUB_TOKEN`, `GITHUB_WEBHOOK_SECRET`) are resolved from environment variables only.

---

## Architecture & Safety Boundaries

```mermaid
flowchart LR
    Ingest["HTTP API / GitHub Webhook (HMAC-SHA256)"] --> Queue["Async Worker (202 Accepted)"]
    Queue --> Triage["Triage Agent + pgvector Dedup"]
    Triage -->|Duplicate >= 0.9| Escalate["Calibrated Escalation Report"]
    Triage --> Repro["Reproduction Agent (N-run determinism)"]
    Repro -->|Not reproduced| Escalate
    Repro --> Bisect["Skip-Aware Git Bisect (exit 125 on build fail)"]
    Bisect --> Localize["Localize Agent (Ochiai SBFL + git grep + LLM)"]
    Localize --> Fix["Iterative LLMFixAgent (AST context, SEARCH/REPLACE, fail-fast repro)"]
    Fix --> Validate["Validation Agent (repro + suite + scoped lint + LLM Reviewer)"]
    Validate --> Gate{"Measurable Confidence Gate"}
    Gate -->|"Pass hard gates & composite >= threshold"| DraftPR["GitHub Draft PR Publisher (draft=True)"]
    Gate -->|"Hard-gate fail or low confidence"| Escalate

    subgraph GVisor["gVisor Sandbox Boundary (--runtime=runsc, --network=none)"]
        Repro
        Bisect
        Localize
        Fix
        Validate
    end

    subgraph ControlPlane["Control Plane (Host / Cloud)"]
        Providers["LLM & Embedding Providers (Ollama / OpenAI / Gemini / Anthropic)"]
        DB["Postgres + pgvector (runs, append-only agent_events, patches, issue_embeddings)"]
    end

    Fix -.-> Providers
    Localize -.-> Providers
    Triage -.-> DB
    Queue -.-> DB
```

### Module Layout

| Layer | Location | Key Capabilities |
|---|---|---|
| Sandbox & Profiles | `app/sandbox/` | `Sandbox` protocol, pluggable factory (`gvisor`, OS-agnostic `remote_microvm`, explicit `docker_vm`), Python & JVM (Maven/Gradle) execution profiles |
| Triage & Dedup | `app/agents/triage.py` | Taxonomy classification, severity rules, `PgVectorDuplicateFinder` (cosine similarity + auto-indexing) |
| Reproduction & Bisection | `app/agents/reproduction.py`, `app/agents/bisection.py` | N-run determinism check, regression probe, skip-aware `git bisect run` capturing `introducing_diff` |
| Fault Localization & SBFL | `app/agents/localize.py`, `app/agents/sbfl.py`, `app/agents/coverage.py` | In-sandbox Python `coverage` + Java JaCoCo XML collectors, Ochiai ranking, `git ls-files` + `git grep` verification |
| Code-Aware Iterative Fix | `app/agents/fix.py` | AST/windowed source assembly, 3-tier atomic `SEARCH`/`REPLACE` applier, fail-fast repro gate, `max_repair_turns` error feedback |
| Validation & Confidence | `app/agents/validation.py`, `app/orchestrator/confidence.py` | Fresh patch application, repro + full suite + scoped `ruff` check, LLM reviewer verdict, hard-gate + weighted composite |
| Providers & Cost Tracking | `app/providers/` | Local `OllamaProvider` + hosted `OpenAICompatibleProvider`, `GeminiProvider`, `AnthropicProvider` with 429/5xx backoff and `contextvars` token/USD tracking |
| Orchestrator & HTTP API | `app/orchestrator/` | Hand-rolled audited DAG, async `POST /runs` (`202`), `GET /runs/{id}/events`, HMAC-verified `POST /webhooks/github` |
| Draft PR Publisher | `app/vcs/publisher.py` | `LocalDraftPRPublisher` (default) and `GitHubDraftPRPublisher` (Git Data API, `draft=True`, non-default branches) |
| Eval & Calibration | `app/eval/`, `scripts/` | Stratified SWE-bench Verified slice CLI, JSONL result logging, threshold sweep, SVG calibration plot, Linux+gVisor scripts |

---

## Quick Start

```bash
make setup      # create venv, install deps via uv, install pre-commit hooks
make test       # fast deterministic unit suite (195 tests, offline, mocked providers)
make lint       # ruff check + ruff format --check
make typecheck  # mypy --strict
make migrate    # alembic upgrade head (requires DATABASE_URL)
make run        # uvicorn app.orchestrator.main:app --reload
```

### Pluggable Sandbox Backends (Platform-Agnostic)

All untrusted execution goes through the `Sandbox` seam (`app/sandbox/interface.py`), selectable by config in `app/config/default.yaml` without changing agent code (never silently falling back to `runc`):

| `sandbox.backend` | OS Support | Isolation Boundary |
|---|---|---|
| `gvisor` *(default)* | Linux (or macOS via Colima/Lima with `runsc`) | Docker + gVisor `runsc` user-space kernel (`--network=none`, `cap_drop=ALL`, RO rootfs, non-root `10001:10001`) |
| `remote_microvm` | **macOS, Windows, Linux** *(no local Docker)* | Ephemeral remote Firecracker / gVisor microVM service over HTTPS (`remote_endpoint` + `remote_api_key_env`) |
| `docker_vm` *(explicit opt-in)* | macOS / Windows desktop Docker VM | Desktop hypervisor VM + full container hardening (`--network=none`, `cap_drop=ALL`, RO rootfs, `no-new-privileges`, caps) |

### Running the Remote MicroVM / gVisor Gateway

To keep your orchestrator OS-agnostic (macOS / Windows / serverless) while executing untrusted code inside real gVisor (`runsc`) containers on a Linux host:

```bash
# On a Linux + gVisor host:
export SANDBOX_GATEWAY_TOKEN="change-me"
uv run uvicorn app.sandbox.gateway:app --host 0.0.0.0 --port 8090

# On macOS (or local Docker Compose stack):
docker compose up -d          # starts Postgres+pgvector and the FastAPI orchestrator
# Or run real gVisor natively on macOS via Colima:
./scripts/setup_macos_colima_gvisor.sh
```

### Configuration & Mixed Providers

Per-agent models, sampling, repair turns, context budgets, and the calibrated confidence threshold live in [`app/config/default.yaml`](app/config/default.yaml). Swap any agent independently (for example, frontier model for `fix`/`selection`, fast model for `reproduction`/`reviewer`) by changing `provider`, `model`, and `api_key_env`:

```yaml
agents:
  fix:
    provider: gemini          # ollama | openai | openai_compatible | openrouter | vllm | gemini | anthropic
    model: "gemini-2.5-pro"
    api_key_env: "GEMINI_API_KEY"
  reviewer:
    provider: openai
    model: "gpt-4o-mini"
    api_key_env: "OPENAI_API_KEY"
```

### HTTP Endpoints

| Method & Path | Purpose |
|---|---|
| `POST /runs` | Enqueue a `BugReport` asynchronously (`202 Accepted` with `run_id`, `status: "queued"`) |
| `GET /runs/{run_id}` | Poll current status (`queued` / `running` / `draft_pr` / `escalated` / `failed`), triage metadata, and confidence |
| `GET /runs/{run_id}/events` | Inspect the append-only `agent_events` audit timeline (including per-node token usage, model, latency, and USD cost) |
| `GET /runs/{run_id}/escalation` | Retrieve the self-contained human-handoff report for an escalated run |
| `POST /webhooks/github` | HMAC-SHA256 (`X-Hub-Signature-256`) verified GitHub `issues` webhook (`auto-triage` label trigger -> `202 Accepted`) |
| `GET /healthz` | Liveness check |

---

## Sample End-to-End Traces

### 1. Autonomous Draft PR Lifecycle

```bash
# 1. Enqueue a bug report (non-blocking 202 Accepted)
curl -s -X POST http://localhost:8000/runs \
  -H "Content-Type: application/json" \
  -d '{"repo":"octo/widget","base_ref":"main","source":"github_issue","source_ref":"#42","title":"IndexError on empty batch","body":"first([]) raises IndexError in src/mod.py:4"}'
# -> 202 Accepted: {"run_id": "8c1e...", "status": "queued"}

# 2. Poll completion + audit events (tokens & cost tracked per node)
curl -s http://localhost:8000/runs/8c1e...
# -> {"run_id": "8c1e...", "status": "draft_pr", "severity": "high", "component": "runtime", "confidence": 0.91}

curl -s http://localhost:8000/runs/8c1e.../events
# -> {"run_id": "8c1e...", "events": [
#      {"agent": "triage",       "phase": "exit", "outputs": {"severity": "high", "component": "runtime"}},
#      {"agent": "reproduction", "phase": "exit", "signals": {"reproduce_rate": 1.0}},
#      {"agent": "bisection",    "phase": "exit", "signals": {"bisection_certainty": 1.0}},
#      {"agent": "localize",     "phase": "exit", "signals": {"usage": {"total_tokens": 1840, "cost_usd": 0.0041}}},
#      {"agent": "fix",          "phase": "exit", "signals": {"usage": {"calls": 2, "total_tokens": 9120, "cost_usd": 0.0312}}},
#      {"agent": "validation",   "phase": "exit", "outputs": {"repro_after_patch_passes": true, "regression_free": true, "static_analysis_clean": 1.0, "reviewer_verdict": 0.92}}
#    ]}
```

### 2. Calibrated Human Escalation (`GET /runs/{id}/escalation`)

When a hard gate fails (e.g., a candidate fixes the repro but breaks an existing test) or the composite confidence falls below the calibrated threshold, the pipeline refuses to open a PR and persists a self-contained handoff report:

```json
{
  "run_id": "3f9a...",
  "reason": "gate_failed:regression_free",
  "report": {
    "reason": "gate_failed:regression_free",
    "triage": {"severity": "high", "component": "runtime", "is_duplicate": false},
    "repro": {"language": "python", "reproduced": true, "reproduce_rate": 1.0, "n_runs": 5},
    "bisection": {"conclusive": true, "introducing_commit": "deadbeef...", "skip_ratio": 0.0},
    "gate": {
      "escalate": true,
      "composite": 0.64,
      "hard_gate_failures": ["regression_free"]
    },
    "candidates": [{"kind": "selected", "files_touched": 1, "lines_touched": 6, "repro_passed": true, "regression_free": false}]
  }
}
```

---

## Benchmarks & Calibration (SWE-bench Verified)

> **Policy:** No fabricated or extrapolated metrics are committed to this repository. Every metric below is generated verbatim from a logged JSONL run artifact ([`docs/benchmarks/results.jsonl`](docs/benchmarks/results.jsonl)) produced under real Linux + gVisor (`runsc`) isolation on GitHub Actions.

### Baseline Run (Groq Free Tier, 10-Instance Stratified Slice under Real gVisor)

Executed via [`.github/workflows/eval.yml`](.github/workflows/eval.yml) (run `51925861777`, [`app/config/eval_groq.yaml`](app/config/eval_groq.yaml), `openai/gpt-oss-120b` fix/selection + `openai/gpt-oss-20b` localize/review, `k=1`, `max_repair_turns=1`, `max_context_chars=14000`, `seed=42`, official `swebench/sweb.eval.x86_64.*` Docker images inside `--runtime=runsc --network=none`):

| Metric | Value | Source |
|---|---:|---|
| Instances evaluated | **10** (10 distinct repos) | [`swebench_verified_slice_10.json`](docs/benchmarks/swebench_verified_slice_10.json) |
| Infrastructure crashes | **0 / 10 (0.0%)** | [`SUMMARY.md`](docs/benchmarks/SUMMARY.md) |
| Deterministic reproduction rate | **10 / 10 (100.0%)** | [`SUMMARY.md`](docs/benchmarks/SUMMARY.md) |
| Patch apply rate | **4 / 10 (40.0%)** | [`SUMMARY.md`](docs/benchmarks/SUMMARY.md) |
| False-positive Draft PRs opened | **0 / 10 (0.0%)** | Hard gates safely escalated all 10 |
| Ground-truth resolve rate (`pass@1`) | **0 / 10 (0.0%)** | [`results.jsonl`](docs/benchmarks/results.jsonl) |
| Median wall-clock duration | **69.7 s / instance** | [`SUMMARY.md`](docs/benchmarks/SUMMARY.md) |
| Mean tokens / run | **13,900** (`$0.0000` free tier) | [`SUMMARY.md`](docs/benchmarks/SUMMARY.md) |

![Autofix Precision vs. Recall Calibration Curve](docs/benchmarks/calibration.svg)

#### Honest Failure-Mode Analysis (from Logged Traces)
- **Safety gate precision held at 0% false-positive Draft PRs:** On all 4 applied patches (including `pallets__flask-5014` at composite `0.82`, which passed `repro_after_patch` but failed a regression check), the hard gates (`repro_after_patch`, `regression`) caught the failures and routed cleanly to escalation rather than opening a broken Draft PR.
- **Groq free-tier TPM/TPD ceiling (8k TPM / 200k TPD):** Staying within Groq's 8,000 TPM free tier required capping `max_context_chars` at 14k–16k with `k=1`, causing 6/10 large-file instances (`no_candidate`) to miss deep functions before symbol-ranked AST windowing landed (PR #6–#9).
- **Air-gapped sandbox vs. legacy network tests:** On `psf__requests-1766` (verified in follow-up trace `51934973891`), the pipeline localized `requests/auth.py` #1 and synthesized the exact 1-line RFC fix (`reviewer_verdict=1.0`), but `test_requests.py` attempts live outbound HTTP requests to `httpbin.org`, which our `--network=none` rail intentionally blocks.

### Reproducing or Scaling to the Full 40-Instance Stratified Slice

A deterministic, repo-stratified 40-instance slice across all 12 SWE-bench Verified repositories is committed at [`docs/benchmarks/swebench_verified_slice.json`](docs/benchmarks/swebench_verified_slice.json) (`seed=42`). Trigger a 10–40 instance run directly in GitHub Actions (**Actions -> SWE-bench Verified Evaluation (gVisor) -> Run workflow**) with a higher-TPM provider key (`GROQ_API_KEY` Developer tier, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY`), or run locally on Linux / macOS Colima+gVisor:

```bash
# 1. Provision gVisor on Linux (or ./scripts/setup_macos_colima_gvisor.sh on macOS)
./scripts/setup_linux_gvisor.sh

# 2. Fetch the 40-instance stratified slice & run the full pipeline + calibration
export GEMINI_API_KEY=...   # or GROQ_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
./scripts/run_eval.sh eval_results/swebench_verified_40.jsonl app/config/eval_gemini.yaml
```

Regenerate `SUMMARY.md` and `calibration.svg` offline from any saved JSONL log:

```bash
uv run python -m app.eval.cli summarize \
  --results docs/benchmarks/results.jsonl \
  --summary-out docs/benchmarks/SUMMARY.md \
  --svg-out docs/benchmarks/calibration.svg
```

---

## Testing Tiers

- **`unit`** (`make test`): 195 deterministic, offline tests with mocked providers and fake sandboxes — runs under `pytest-randomly` to catch order dependence.
- **`integration`** (`make test-int`): 10 real Docker + gVisor (`runsc`) sandbox-escape & persistence tests, real Postgres + `pgvector` persistence tests, and live git-bisection acceptance tests (automated in [`.github/workflows/ci.yml`](.github/workflows/ci.yml); skips cleanly if `runsc` is unavailable, never falls back to `runc`).
- **`eval`** (`make eval`): SWE-bench Verified (Python, official Docker images under gVisor) and Multi-SWE-bench (Java) benchmarks on demand via [`.github/workflows/eval.yml`](.github/workflows/eval.yml).

## References

SapFix (Meta), Getafix (Meta), AutoCodeRover / SpecRover, SWE-agent, SWE-bench Verified, Multi-SWE-bench, and gVisor. See [`docs/spec.md`](docs/spec.md) for full citations.

## License

MIT. See [`LICENSE`](LICENSE).
