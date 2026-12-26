"""Unit tests for the Workstream 5 eval CLI, calibration SVG, and summary report."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from app.eval.cli import main, stratified_sample
from app.eval.metrics import LabeledScore, pick_operating_point, threshold_sweep
from app.eval.report import (
    failure_mode_breakdown,
    render_calibration_svg,
    render_summary_markdown,
)
from app.eval.runner import EvalResult, load_results_jsonl, write_results_jsonl
from app.eval.swebench import Instance


def _sample_results() -> list[EvalResult]:
    return [
        EvalResult(
            instance_id="django__django-1",
            status="draft_pr",
            confidence=0.92,
            resolved=True,
            reproduced=True,
            patch_applied=True,
            duration_s=45.0,
            tokens=12_000,
            cost_usd=0.06,
            had_bisection_prior=True,
        ),
        EvalResult(
            instance_id="django__django-2",
            status="draft_pr",
            confidence=0.81,
            resolved=True,
            reproduced=True,
            patch_applied=True,
            duration_s=60.0,
            tokens=15_000,
            cost_usd=0.08,
            had_bisection_prior=False,
        ),
        EvalResult(
            instance_id="sympy__sympy-3",
            status="draft_pr",
            confidence=0.72,
            resolved=False,
            reproduced=True,
            patch_applied=True,
            duration_s=70.0,
            tokens=18_000,
            cost_usd=0.10,
            had_bisection_prior=False,
        ),
        EvalResult(
            instance_id="scikit-learn__scikit-learn-4",
            status="escalated",
            confidence=None,
            resolved=False,
            reproduced=False,
            patch_applied=False,
            duration_s=20.0,
            tokens=3_000,
            cost_usd=0.01,
            escalation_reason="no_repro",
            had_bisection_prior=False,
        ),
        EvalResult(
            instance_id="pytest-dev__pytest-5",
            status="escalated",
            confidence=0.45,
            resolved=False,
            reproduced=True,
            patch_applied=True,
            duration_s=50.0,
            tokens=10_000,
            cost_usd=0.05,
            escalation_reason="gate_failed:regression_free",
            had_bisection_prior=True,
        ),
    ]


def test_jsonl_roundtrip_preserves_eval_metrics(tmp_path: Path) -> None:
    out = tmp_path / "results.jsonl"
    results = _sample_results()
    write_results_jsonl(results, out)
    loaded = load_results_jsonl(out)
    assert loaded == results


def test_failure_mode_breakdown_and_summary_markdown() -> None:
    results = _sample_results()
    breakdown = failure_mode_breakdown(results)
    assert breakdown["resolved"] == 2
    assert breakdown["draft_pr_unresolved"] == 1
    assert breakdown["no_repro"] == 1
    assert breakdown["gate_failed:regression_free"] == 1

    md = render_summary_markdown(results, min_precision=0.90)
    assert "40.0%" in md  # 2/5 resolve rate
    assert "Cost per resolved bug" in md
    assert "Bisection Prior" in md
    assert "Threshold Sweep" in md
    assert "Failure-Mode Taxonomy" in md


def test_calibration_svg_is_valid_xml_with_curves() -> None:
    labeled = [
        LabeledScore(composite=0.92, correct=True),
        LabeledScore(composite=0.81, correct=True),
        LabeledScore(composite=0.72, correct=False),
        LabeledScore(composite=0.45, correct=False),
    ]
    sweep = threshold_sweep(labeled, [0.4, 0.6, 0.75, 0.85, 0.95])
    op = pick_operating_point(sweep, min_precision=0.90)
    svg = render_calibration_svg(sweep, operating_point=op)

    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "Precision" in svg
    assert "Recall" in svg
    assert f"{op:.2f}" in svg


def test_stratified_sample_balances_repositories_deterministically() -> None:
    instances = [
        Instance(instance_id=f"r{r}-{i}", repo=f"org/r{r}", base_commit="c", problem_statement="p")
        for r in range(3)
        for i in range(10)
    ]
    s1 = stratified_sample(instances, n=6, seed=42)
    s2 = stratified_sample(instances, n=6, seed=42)
    assert [x.instance_id for x in s1] == [x.instance_id for x in s2]
    assert len(s1) == 6
    # All 3 repos must be evenly represented (2 each).
    repos = [x.repo for x in s1]
    assert repos.count("org/r0") == 2
    assert repos.count("org/r1") == 2
    assert repos.count("org/r2") == 2


def test_cli_summarize_writes_markdown_and_svg(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    summary_path = tmp_path / "SUMMARY.md"
    svg_path = tmp_path / "calibration.svg"
    write_results_jsonl(_sample_results(), results_path)

    rc = main(
        [
            "summarize",
            "--results",
            str(results_path),
            "--summary-out",
            str(summary_path),
            "--svg-out",
            str(svg_path),
            "--min-precision",
            "0.90",
        ]
    )
    assert rc == 0
    assert summary_path.exists()
    assert svg_path.exists()
    assert "Failure-Mode Taxonomy" in summary_path.read_text()
    assert svg_path.read_text().lstrip().startswith("<svg")


def test_cloning_sandbox_enables_network_only_for_fetch_and_validates_repo() -> None:
    import pytest
    from app.eval.cli import CloningSandbox
    from app.sandbox.interface import RunResult, Workspace

    calls: list[tuple[list[str], bool]] = []

    class InnerSandbox:
        def prepare(self, repo: str, ref: str) -> Workspace:
            return Workspace(repo=repo, ref=ref, volume="vol")

        def run(self, cmd: list[str], timeout: int, *, network: bool = False) -> RunResult:
            calls.append((list(cmd), network))
            return RunResult(stdout="", stderr="", exit_code=0, duration=0.01, timed_out=False)

        def read_file(self, path: str) -> bytes:
            return b""

        def write_file(self, path: str, data: bytes) -> None:
            return None

        def destroy(self) -> None:
            return None

    sbx = CloningSandbox(InnerSandbox())
    sbx.prepare("django/django", "deadbeef")
    sbx.run(["pytest", "-q"], timeout=60)
    assert calls[0][1] is True  # clone/fetch needs network
    assert calls[1][1] is False  # untrusted tests stay network=False

    with pytest.raises(ValueError, match="Invalid GitHub repo"):
        sbx.prepare("../bad/repo", "deadbeef")


def test_fetch_hf_swebench_instances_paginates_and_maps_rows() -> None:
    import httpx
    from app.eval.swebench import fetch_hf_swebench_instances

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params.get("offset", "0"))
        if offset == 0:
            return httpx.Response(
                200,
                json={
                    "num_rows_total": 2,
                    "rows": [
                        {
                            "row": {
                                "instance_id": "django__django-100",
                                "repo": "django/django",
                                "base_commit": "abc1234",
                                "problem_statement": "QuerySet bug\nDetails",
                                "FAIL_TO_PASS": '["tests/test_q.py::test_one"]',
                                "test_patch": "diff --git a/t.py b/t.py\n",
                                "patch": "diff --git a/s.py b/s.py\n",
                            }
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "num_rows_total": 2,
                "rows": [
                    {
                        "row": {
                            "instance_id": "sympy__sympy-200",
                            "repo": "sympy/sympy",
                            "base_commit": "def5678",
                            "problem_statement": "Simplify bug",
                            "FAIL_TO_PASS": ["sympy/tests/test_s.py::test_two"],
                            "test_patch": "",
                            "patch": "",
                        }
                    }
                ],
            },
        )

    instances = fetch_hf_swebench_instances(
        page_size=1,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert [i.instance_id for i in instances] == ["django__django-100", "sympy__sympy-200"]
    assert instances[0].fail_to_pass == ["tests/test_q.py::test_one"]
    assert instances[0].reference_patch == "diff --git a/s.py b/s.py\n"
    assert instances[1].fail_to_pass == ["sympy/tests/test_s.py::test_two"]
