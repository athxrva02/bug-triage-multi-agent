"""SWE-bench Verified adapter (spec Section 8).

Each SWE-bench instance is an input (issue + repo@base_commit + fail-to-pass
test) and a ground truth (reference patch). This module loads instances from a
JSONL slice and maps them onto the pipeline's :class:`BugReport`, plus a repro
synthesizer that hands the fail-to-pass test to the Reproduction agent. The real
dataset download and per-instance environments belong to the eval tier; nothing
here reaches the network.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from app.agents.types import BugReport

_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


class Instance(BaseModel):
    """A single SWE-bench Verified instance."""

    instance_id: str
    repo: str  # owner/name
    base_commit: str
    problem_statement: str
    fail_to_pass: list[str] = Field(default_factory=list)
    test_patch: str = ""
    reference_patch: str = ""


def load_instances(path: str | Path) -> list[Instance]:
    """Load instances from a JSONL file (one instance per line)."""
    lines = Path(path).read_text().splitlines()
    return [Instance.model_validate(json.loads(line)) for line in lines if line.strip()]


def _parse_fail_to_pass(raw: object) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [raw]
    return []


def fetch_hf_swebench_instances(
    *,
    dataset: str = "princeton-nlp/SWE-bench_Verified",
    config: str = "default",
    split: str = "test",
    page_size: int = 100,
    client: httpx.Client | None = None,
) -> list[Instance]:
    """Fetch SWE-bench Verified rows via the public HuggingFace Datasets Server API."""
    owns_client = client is None
    http = client or httpx.Client(timeout=60.0)
    instances: list[Instance] = []
    offset = 0
    try:
        while True:
            resp = http.get(
                _HF_ROWS_URL,
                params={
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": page_size,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("rows") or []
            if not rows:
                break
            for item in rows:
                row = item.get("row") or {}
                instances.append(
                    Instance(
                        instance_id=str(row["instance_id"]),
                        repo=str(row["repo"]),
                        base_commit=str(row["base_commit"]),
                        problem_statement=str(row.get("problem_statement") or ""),
                        fail_to_pass=_parse_fail_to_pass(
                            row.get("FAIL_TO_PASS") or row.get("fail_to_pass")
                        ),
                        test_patch=str(row.get("test_patch") or ""),
                        reference_patch=str(row.get("patch") or row.get("reference_patch") or ""),
                    )
                )
            offset += len(rows)
            total = int(payload.get("num_rows_total") or 0)
            if total and offset >= total:
                break
    finally:
        if owns_client:
            http.close()
    return instances


def to_bug_report(instance: Instance) -> BugReport:
    """Map an instance onto the pipeline input."""
    title = (
        instance.problem_statement.strip().splitlines()[0]
        if instance.problem_statement
        else (instance.instance_id)
    )
    return BugReport(
        repo=instance.repo,
        base_ref=instance.base_commit,
        source="swebench",
        source_ref=instance.instance_id,
        title=title[:200],
        body=instance.problem_statement,
    )


class InstanceReproSynthesizer:
    """Phase 2 synthesizer: the repro is the instance's fail-to-pass test."""

    def __init__(self, instance: Instance) -> None:
        self._instance = instance

    def synthesize(self, report: BugReport, attempt: int) -> str | None:
        if self._instance.test_patch:
            return self._instance.test_patch
        if self._instance.fail_to_pass:
            return "# fail-to-pass\n" + "\n".join(self._instance.fail_to_pass)
        return None
