"""Eval slice runner (spec Section 8).

Drives the pipeline over a slice of instances, guaranteeing every instance
produces a result and none crash the orchestrator. Collects the metrics the spec
asks for: resolve rate, draft-PR vs. escalation counts, repro/apply rates,
token/cost accounting, failure modes, and median wall-clock time.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from app.eval.swebench import Instance
from app.orchestrator.dag import RunOutcome

# run_one drives one instance to an outcome; scorer labels resolution against the
# instance's ground truth (e.g. the fail-to-pass test on the produced patch).
RunOne = Callable[[Instance], RunOutcome]
Scorer = Callable[[Instance, RunOutcome], bool]


class EvalResult(BaseModel):
    instance_id: str
    status: str  # 'draft_pr' | 'escalated' | 'crashed'
    confidence: float | None
    resolved: bool
    duration_s: float
    reproduced: bool = False
    patch_applied: bool = False
    tokens: int = 0
    cost_usd: float = 0.0
    escalation_reason: str | None = None
    had_bisection_prior: bool = False
    error: str | None = None


class EvalReport(BaseModel):
    results: list[EvalResult]
    n: int
    resolve_rate: float
    draft_pr: int
    escalated: int
    crashed: int
    median_time_s: float


def _extract_reproduced(outcome: RunOutcome) -> bool:
    if outcome.status == "draft_pr":
        return True
    if outcome.report is not None:
        repro = outcome.report.get("repro")
        if isinstance(repro, dict):
            return bool(repro.get("reproduced"))
    return outcome.escalation_reason not in {"no_repro", "likely_duplicate"}


def _extract_patch_applied(outcome: RunOutcome) -> bool:
    if outcome.selected_patch is not None:
        return True
    if outcome.report is not None:
        candidates = outcome.report.get("candidates")
        if isinstance(candidates, list):
            return len(candidates) > 0
    return False


def _extract_bisection_prior(outcome: RunOutcome) -> bool:
    if outcome.report is not None:
        bisection = outcome.report.get("bisection")
        if isinstance(bisection, dict):
            return bool(bisection.get("conclusive"))
    return False


def run_slice(instances: list[Instance], run_one: RunOne, scorer: Scorer) -> EvalReport:
    """Run every instance; catch crashes so one failure never aborts the slice."""
    results: list[EvalResult] = []
    for instance in instances:
        started = time.monotonic()
        try:
            outcome = run_one(instance)
            duration = time.monotonic() - started
            resolved = outcome.status == "draft_pr" and scorer(instance, outcome)
            results.append(
                EvalResult(
                    instance_id=instance.instance_id,
                    status=outcome.status,
                    confidence=outcome.confidence,
                    resolved=resolved,
                    reproduced=_extract_reproduced(outcome),
                    patch_applied=_extract_patch_applied(outcome),
                    duration_s=duration,
                    tokens=outcome.total_tokens,
                    cost_usd=outcome.cost_usd,
                    escalation_reason=outcome.escalation_reason,
                    had_bisection_prior=_extract_bisection_prior(outcome),
                )
            )
        except Exception as exc:
            results.append(
                EvalResult(
                    instance_id=instance.instance_id,
                    status="crashed",
                    confidence=None,
                    resolved=False,
                    duration_s=time.monotonic() - started,
                    escalation_reason="crashed",
                    error=repr(exc),
                )
            )
    return _summarize(results)


def write_results_jsonl(results: list[EvalResult], path: str | Path) -> None:
    """Persist per-instance eval results as JSONL (one JSON object per line)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [r.model_dump_json() for r in results]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_results_jsonl(path: str | Path) -> list[EvalResult]:
    """Load per-instance eval results from a JSONL file."""
    raw_lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [EvalResult.model_validate_json(line) for line in raw_lines if line.strip()]


def _summarize(results: list[EvalResult]) -> EvalReport:
    n = len(results)
    resolved = sum(1 for r in results if r.resolved)
    return EvalReport(
        results=results,
        n=n,
        resolve_rate=(resolved / n) if n else 0.0,
        draft_pr=sum(1 for r in results if r.status == "draft_pr"),
        escalated=sum(1 for r in results if r.status == "escalated"),
        crashed=sum(1 for r in results if r.status == "crashed"),
        median_time_s=statistics.median([r.duration_s for r in results]) if results else 0.0,
    )
