# Portfolio Summary (`athxrva02.github.io`)

**Project Title:** Automated Bug Triage & Repair Agent (`bug-triage-multi-agent`)

**Tags:** `Python`, `FastAPI`, `gVisor`, `Postgres`, `pgvector`, `SBFL`, `Git Bisect`, `SWE-bench`

**Bullets:**
- Engineered a safety-hardened multi-agent bug-triage and patch-repair pipeline (FastAPI + audited DAG + append-only Postgres audit log + `pgvector` semantic dedup) with pluggable sandbox backends (`gvisor`, OS-agnostic `remote_microvm`, `docker_vm`) that runs all untrusted builds, deterministic reproductions, skip-aware `git bisect`, and Python/Java SBFL coverage inside ephemeral **gVisor (`runsc`)** containers with network disabled.
- Built a code-aware iterative repair loop (symbol-ranked AST context assembly, 3-tier atomic `SEARCH`/`REPLACE` editing, fail-fast repro gating, hosted OpenAI/Gemini/Anthropic/Groq + local Ollama adapters with per-node token/cost telemetry) paired with a measurable-signal confidence gate and GitHub Actions SWE-bench Verified evaluation harness (verified 100% repro, 0% crashes, and 0% false-positive Draft PRs across a live 10-repo gVisor baseline, with 195 unit tests + 10 real gVisor/Postgres/bisect integration tests passing in CI).
