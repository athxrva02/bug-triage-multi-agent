"""FastAPI HTTP surface for the orchestrator (spec Section 5).

Exposes async ingestion (``POST /runs`` returning ``202 Accepted``), run status
(``GET /runs/{run_id}``), append-only audit events (``GET /runs/{run_id}/events``),
escalation retrieval (``GET /runs/{run_id}/escalation``), and HMAC-verified
GitHub issue webhook ingestion (``POST /webhooks/github``).

The pipeline runner and store are injected so the surface is testable without a
database or Docker. This module takes no autonomous action on any repo beyond
what the pipeline itself does (draft PR or escalate).
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import logging
import threading
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.agents.types import BugReport
from app.orchestrator.dag import RunOutcome

logger = logging.getLogger(__name__)

RunPipeline = Callable[..., RunOutcome]


@runtime_checkable
class RunReader(Protocol):
    def create_run(self, report: BugReport, *, status: str = "running") -> str: ...
    def get_run(self, run_id: str) -> dict[str, object] | None: ...
    def get_escalation(self, run_id: str) -> tuple[str, dict[str, object]] | None: ...
    def list_events(self, run_id: str) -> list[dict[str, object]]: ...
    def finish_run(self, run_id: str, status: str, confidence: float | None) -> None: ...


class IngestResponse(BaseModel):
    run_id: str
    status: str
    confidence: float | None = None
    escalation_reason: str | None = None


def verify_github_signature(secret: str, payload: bytes, signature_header: str | None) -> bool:
    """Verify GitHub ``X-Hub-Signature-256`` HMAC-SHA256 in constant time."""
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = (
        "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    ).encode("utf-8")
    return hmac.compare_digest(expected, signature_header.encode("utf-8"))


def _issue_webhook_to_bug_report(
    payload: dict[str, Any], *, trigger_label: str
) -> BugReport | None:
    action = str(payload.get("action") or "")
    if action not in {"opened", "labeled", "reopened"}:
        return None
    issue = payload.get("issue")
    repo = payload.get("repository")
    if not isinstance(issue, dict) or not isinstance(repo, dict):
        return None
    raw_labels = issue.get("labels") or []
    labels = [str(lbl["name"]) for lbl in raw_labels if isinstance(lbl, dict) and lbl.get("name")]
    if action == "labeled":
        added_label = payload.get("label")
        if isinstance(added_label, dict):
            if str(added_label.get("name") or "") != trigger_label:
                return None
        elif trigger_label not in labels:
            return None
    elif trigger_label not in labels:
        return None
    full_name = str(repo.get("full_name") or "").strip()
    default_branch = str(repo.get("default_branch") or "main").strip()
    number = issue.get("number")
    title = str(issue.get("title") or "").strip()
    if not full_name or number is None or not title:
        return None
    return BugReport(
        repo=full_name,
        base_ref=default_branch,
        source="github_issue",
        source_ref=f"#{number}",
        title=title,
        body=str(issue.get("body") or ""),
        labels=labels,
    )


def _invoke_pipeline(
    run_pipeline: RunPipeline,
    reader: RunReader,
    report: BugReport,
    run_id: str,
    semaphore: threading.Semaphore,
) -> None:
    sig = inspect.signature(run_pipeline)
    accepts_run_id = "run_id" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    with semaphore:
        try:
            if accepts_run_id:
                run_pipeline(report, run_id=run_id)
            else:
                outcome = run_pipeline(report)
                reader.finish_run(run_id, outcome.status, outcome.confidence)
        except Exception:
            logger.exception("Background triage run failed", extra={"run_id": run_id})
            reader.finish_run(run_id, "failed", None)


def create_app(
    run_pipeline: RunPipeline,
    reader: RunReader,
    *,
    webhook_secret: str | None = None,
    webhook_trigger_label: str = "auto-triage",
    max_concurrent_runs: int = 4,
) -> FastAPI:
    app = FastAPI(title="Bug Triage Orchestrator")
    semaphore = threading.Semaphore(max(1, max_concurrent_runs))

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/runs", response_model=IngestResponse, status_code=202)
    def ingest(report: BugReport, background_tasks: BackgroundTasks) -> IngestResponse:
        run_id = reader.create_run(report, status="queued")
        background_tasks.add_task(_invoke_pipeline, run_pipeline, reader, report, run_id, semaphore)
        return IngestResponse(run_id=run_id, status="queued")

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, object]:
        run = reader.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return {"run_id": run_id, **run}

    @app.get("/runs/{run_id}/events")
    def get_run_events(run_id: str) -> dict[str, object]:
        if reader.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="run not found")
        return {"run_id": run_id, "events": reader.list_events(run_id)}

    @app.get("/runs/{run_id}/escalation")
    def get_escalation(run_id: str) -> dict[str, object]:
        escalation = reader.get_escalation(run_id)
        if escalation is None:
            raise HTTPException(status_code=404, detail="no escalation for this run")
        reason, report = escalation
        return {"run_id": run_id, "reason": reason, "report": report}

    @app.post("/webhooks/github", status_code=202)
    async def github_webhook(
        request: Request,
        background_tasks: BackgroundTasks,
        x_github_event: str | None = Header(default=None),
        x_hub_signature_256: str | None = Header(default=None),
    ) -> JSONResponse:
        if not webhook_secret:
            raise HTTPException(status_code=503, detail="GitHub webhook secret not configured")
        raw_body = await request.body()
        if not verify_github_signature(webhook_secret, raw_body, x_hub_signature_256):
            raise HTTPException(status_code=401, detail="invalid webhook signature")

        if x_github_event != "issues":
            return JSONResponse(status_code=200, content={"status": "ignored"})

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="invalid JSON payload") from exc

        report = (
            _issue_webhook_to_bug_report(payload, trigger_label=webhook_trigger_label)
            if isinstance(payload, dict)
            else None
        )
        if report is None:
            return JSONResponse(status_code=200, content={"status": "ignored"})

        run_id = reader.create_run(report, status="queued")
        background_tasks.add_task(_invoke_pipeline, run_pipeline, reader, report, run_id, semaphore)
        return JSONResponse(status_code=202, content={"run_id": run_id, "status": "queued"})

    return app
