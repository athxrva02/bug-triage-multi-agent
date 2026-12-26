# Portfolio Summary (`athxrva02.github.io`)

**Project Title:** Automated Bug Triage & Repair Agent (`bug-triage-multi-agent`)

**Tags:** `Python`, `FastAPI`, `gVisor`, `Postgres`, `pgvector`, `SBFL`, `Git Bisect`, `SWE-bench`

**Bullets:**
- Engineered a safety-hardened multi-agent bug-triage and patch-repair pipeline (FastAPI + audited DAG + append-only Postgres audit log + `pgvector` semantic dedup) that executes all untrusted builds, deterministic reproductions, skip-aware `git bisect`, and Python/Java SBFL coverage strictly inside ephemeral **gVisor (`runsc`)** containers with network disabled.
- Built a code-aware iterative repair loop (AST/windowed context assembly, 3-tier atomic `SEARCH`/`REPLACE` editing, fail-fast repro gating, hosted OpenAI/Gemini/Anthropic + local Ollama adapters with per-node token/cost telemetry) paired with a measurable-signal confidence gate and SWE-bench Verified threshold calibration harness that either opens human-gated **Draft PRs** or emits self-contained escalation reports.
