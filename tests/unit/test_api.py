"""Unit tests for the FastAPI orchestrator surface (async 202, events, webhooks).

Uses TestClient with an injected fake pipeline and the in-memory store, so the
HTTP contract is exercised without Docker, a database, or a real pipeline.
"""

from __future__ import annotations

import hashlib
import hmac
import json

from app.agents.types import BugReport
from app.orchestrator.api import create_app
from app.orchestrator.dag import RunOutcome
from app.orchestrator.store import AgentEvent, InMemoryStore
from fastapi.testclient import TestClient


def _report_payload() -> dict[str, object]:
    return {
        "repo": "octo/repo",
        "base_ref": "v1",
        "source": "manual",
        "title": "Crash on empty input",
        "body": "boom",
    }


def _draft_pr_pipeline(store: InMemoryStore):  # type: ignore[no-untyped-def]
    def run(report: BugReport, *, run_id: str | None = None) -> RunOutcome:
        rid = run_id or store.create_run(report)
        store.record_event(AgentEvent(run_id=rid, agent="triage", phase="enter"))
        store.record_event(AgentEvent(run_id=rid, agent="triage", phase="exit"))
        store.finish_run(rid, "draft_pr", 0.85)
        return RunOutcome(run_id=rid, status="draft_pr", confidence=0.85)

    return run


def _escalating_pipeline(store: InMemoryStore):  # type: ignore[no-untyped-def]
    def run(report: BugReport, *, run_id: str | None = None) -> RunOutcome:
        rid = run_id or store.create_run(report)
        store.save_escalation(rid, "no_repro", {"reason": "no_repro", "triage": {}})
        store.finish_run(rid, "escalated", None)
        return RunOutcome(run_id=rid, status="escalated", escalation_reason="no_repro")

    return run


def _sign(secret: str, raw_body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def test_healthz() -> None:
    store = InMemoryStore()
    client = TestClient(create_app(_draft_pr_pipeline(store), store))
    assert client.get("/healthz").json() == {"status": "ok"}


def test_ingest_enqueues_run_and_returns_202_accepted() -> None:
    store = InMemoryStore()
    client = TestClient(create_app(_draft_pr_pipeline(store), store))
    resp = client.post("/runs", json=_report_payload())
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "queued"
    assert body["run_id"]
    # Background task completes and updates the stored run to draft_pr.
    run_resp = client.get(f"/runs/{body['run_id']}")
    assert run_resp.status_code == 200
    assert run_resp.json()["status"] == "draft_pr"
    assert run_resp.json()["confidence"] == 0.85


def test_get_run_status() -> None:
    store = InMemoryStore()
    client = TestClient(create_app(_draft_pr_pipeline(store), store))
    run_id = client.post("/runs", json=_report_payload()).json()["run_id"]
    resp = client.get(f"/runs/{run_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "draft_pr"


def test_get_run_404_for_unknown() -> None:
    store = InMemoryStore()
    client = TestClient(create_app(_draft_pr_pipeline(store), store))
    assert client.get("/runs/does-not-exist").status_code == 404


def test_get_run_events_returns_append_only_timeline() -> None:
    store = InMemoryStore()
    client = TestClient(create_app(_draft_pr_pipeline(store), store))
    run_id = client.post("/runs", json=_report_payload()).json()["run_id"]
    resp = client.get(f"/runs/{run_id}/events")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == run_id
    assert [(e["agent"], e["phase"]) for e in data["events"]] == [
        ("triage", "enter"),
        ("triage", "exit"),
    ]
    assert client.get("/runs/unknown/events").status_code == 404


def test_escalation_retrieval_is_self_contained() -> None:
    store = InMemoryStore()
    client = TestClient(create_app(_escalating_pipeline(store), store))
    run_id = client.post("/runs", json=_report_payload()).json()["run_id"]
    resp = client.get(f"/runs/{run_id}/escalation")
    assert resp.status_code == 200
    body = resp.json()
    assert body["reason"] == "no_repro"
    assert "triage" in body["report"]


def test_escalation_404_when_none() -> None:
    store = InMemoryStore()
    client = TestClient(create_app(_draft_pr_pipeline(store), store))
    run_id = client.post("/runs", json=_report_payload()).json()["run_id"]
    assert client.get(f"/runs/{run_id}/escalation").status_code == 404


def test_github_webhook_verifies_hmac_and_enqueues_labeled_issue() -> None:
    store = InMemoryStore()
    secret = "whsec-test-123"
    captured: list[BugReport] = []

    def pipeline(report: BugReport, *, run_id: str | None = None) -> RunOutcome:
        captured.append(report)
        rid = run_id or store.create_run(report)
        store.finish_run(rid, "draft_pr", 0.9)
        return RunOutcome(run_id=rid, status="draft_pr", confidence=0.9)

    client = TestClient(create_app(pipeline, store, webhook_secret=secret))
    payload = {
        "action": "labeled",
        "repository": {"full_name": "octo/widget", "default_branch": "main"},
        "issue": {
            "number": 42,
            "title": "Crash on None",
            "body": "Traceback...",
            "labels": [{"name": "bug"}, {"name": "auto-triage"}],
        },
    }
    raw = json.dumps(payload).encode("utf-8")

    # Bad signature -> 401
    bad = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "issues",
            "X-Hub-Signature-256": "sha256=deadbeef",
        },
    )
    assert bad.status_code == 401

    # Valid signature -> 202 Accepted
    ok = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "issues",
            "X-Hub-Signature-256": _sign(secret, raw),
        },
    )
    assert ok.status_code == 202
    body = ok.json()
    assert body["status"] == "queued"
    assert len(captured) == 1
    assert captured[0].repo == "octo/widget"
    assert captured[0].base_ref == "main"
    assert captured[0].source == "github_issue"
    assert captured[0].source_ref == "#42"
    assert "auto-triage" in captured[0].labels


def test_github_webhook_ignores_unlabeled_issues_and_rejects_unconfigured_secret() -> None:
    store = InMemoryStore()
    unconfigured = TestClient(create_app(_draft_pr_pipeline(store), store))
    resp = unconfigured.post(
        "/webhooks/github",
        content=b"{}",
        headers={"Content-Type": "application/json", "X-GitHub-Event": "issues"},
    )
    assert resp.status_code == 503

    secret = "whsec-test-123"
    client = TestClient(create_app(_draft_pr_pipeline(store), store, webhook_secret=secret))
    payload = {
        "action": "opened",
        "repository": {"full_name": "octo/widget", "default_branch": "main"},
        "issue": {"number": 7, "title": "Question", "body": "hi", "labels": [{"name": "docs"}]},
    }
    raw = json.dumps(payload).encode("utf-8")
    ignored = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "issues",
            "X-Hub-Signature-256": _sign(secret, raw),
        },
    )
    assert ignored.status_code == 200
    assert ignored.json()["status"] == "ignored"

    # Non-ASCII signature (decoded by ASGI as latin-1) must return False, never raise TypeError.
    from app.orchestrator.api import verify_github_signature

    assert verify_github_signature(secret, raw, "sha256=\xff") is False

    # Adding an unrelated label to an issue that already has auto-triage must be ignored.
    unrelated = {
        "action": "labeled",
        "label": {"name": "priority:low"},
        "repository": {"full_name": "octo/widget", "default_branch": "main"},
        "issue": {
            "number": 42,
            "title": "Crash",
            "body": "boom",
            "labels": [{"name": "auto-triage"}, {"name": "priority:low"}],
        },
    }
    raw_u = json.dumps(unrelated).encode("utf-8")
    ign2 = client.post(
        "/webhooks/github",
        content=raw_u,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "issues",
            "X-Hub-Signature-256": _sign(secret, raw_u),
        },
    )
    assert ign2.status_code == 200
    assert ign2.json()["status"] == "ignored"
