"""CLI entrypoint for reproducible SWE-bench evaluation & calibration.

Usage:
  python -m app.eval.cli slice --input full.jsonl --n 40 --seed 42 \\
      --manifest-out docs/benchmarks/swebench_verified_slice.json \\
      --jsonl-out eval_results/swebench_verified_40.jsonl
  python -m app.eval.cli run --slice eval_results/swebench_verified_40.jsonl \\
      --config app/config/default.yaml --out docs/benchmarks/results.jsonl
  python -m app.eval.cli summarize --results docs/benchmarks/results.jsonl \\
      --summary-out docs/benchmarks/SUMMARY.md --svg-out docs/benchmarks/calibration.svg
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.agents.bisection import GitBisectionAgent
from app.agents.coverage import ProfileCoverageCollector
from app.agents.fix import LLMFixAgent
from app.agents.localize import LLMLocalizeAgent
from app.agents.regression import SandboxRegressionProbe
from app.agents.reproduction import ReproductionAgent
from app.agents.triage import RuleBasedTriageAgent
from app.agents.validation import LLMReviewer, ValidationAgent
from app.config.settings import load_settings
from app.eval.metrics import LabeledScore, pick_operating_point, threshold_sweep
from app.eval.report import (
    DEFAULT_THRESHOLDS,
    render_calibration_svg,
    render_summary_markdown,
)
from app.eval.runner import (
    load_results_jsonl,
    run_slice,
    write_results_jsonl,
)
from app.eval.swebench import (
    Instance,
    InstanceReproSynthesizer,
    fetch_hf_swebench_instances,
    load_instances,
    to_bug_report,
)
from app.orchestrator.composition import _DEFAULT_TAXONOMY
from app.orchestrator.confidence import GateConfig
from app.orchestrator.dag import Agents, Orchestrator, RunOutcome
from app.orchestrator.store import InMemoryStore
from app.providers.factory import build_llm_client
from app.sandbox.factory import build_sandbox_factory
from app.sandbox.interface import RunResult, Sandbox, Workspace
from app.sandbox.profiles import SandboxLanguageDetector
from app.vcs.publisher import LocalDraftPRPublisher, _validate_ref, _validate_repo


def stratified_sample(instances: list[Instance], *, n: int, seed: int = 42) -> list[Instance]:
    """Deterministically sample ``n`` instances balanced across repositories."""
    if n <= 0 or not instances:
        return []
    rng = random.Random(seed)
    by_repo: dict[str, list[Instance]] = defaultdict(list)
    for inst in sorted(instances, key=lambda x: x.instance_id):
        by_repo[inst.repo].append(inst)

    repos = sorted(by_repo)
    for repo in repos:
        rng.shuffle(by_repo[repo])

    selected: list[Instance] = []
    idx = 0
    while len(selected) < n:
        made_progress = False
        for repo in repos:
            bucket = by_repo[repo]
            if idx < len(bucket):
                selected.append(bucket[idx])
                made_progress = True
                if len(selected) >= n:
                    break
        if not made_progress:
            break
        idx += 1
    return selected


def _assert_gvisor_available(docker_client: Any) -> None:
    """Verify Docker has the ``runsc`` runtime registered; never fall back to ``runc``."""
    info = docker_client.info()
    runtimes = info.get("Runtimes") or {}
    if "runsc" not in runtimes:
        raise RuntimeError(
            "gVisor ('runsc') runtime is not registered in Docker. "
            "Refusing to fall back to 'runc'. Run scripts/setup_linux_gvisor.sh on Linux."
        )


def _cmd_slice(args: argparse.Namespace) -> int:
    if args.input:
        instances = load_instances(args.input)
        source_label = str(args.input)
    elif args.hf_dataset:
        instances = fetch_hf_swebench_instances(dataset=args.hf_dataset)
        source_label = f"huggingface:{args.hf_dataset}"
    else:
        raise ValueError("Provide either --input <jsonl> or --hf-dataset <dataset>")

    chosen = stratified_sample(instances, n=args.n, seed=args.seed)
    manifest = {
        "source": source_label,
        "seed": args.seed,
        "count": len(chosen),
        "instance_ids": [inst.instance_id for inst in chosen],
        "repos": sorted({inst.repo for inst in chosen}),
    }
    manifest_path = Path(args.manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.jsonl_out:
        jsonl_path = Path(args.jsonl_out)
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path.write_text(
            "\n".join(inst.model_dump_json() for inst in chosen) + "\n",
            encoding="utf-8",
        )
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    results = load_results_jsonl(args.results)
    summary_md = render_summary_markdown(results, min_precision=args.min_precision)
    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary_md, encoding="utf-8")

    scored = [
        LabeledScore(composite=r.confidence, correct=r.resolved)
        for r in results
        if r.confidence is not None
    ]
    sweep = threshold_sweep(scored, DEFAULT_THRESHOLDS)
    op = pick_operating_point(sweep, min_precision=args.min_precision) if sweep else 0.7
    svg = render_calibration_svg(sweep, operating_point=op)
    svg_path = Path(args.svg_out)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg, encoding="utf-8")
    return 0


class CloningSandbox:
    """Wraps a ``Sandbox`` to clone ``repo`` at ``ref`` during ``prepare()``.

    Only the ``git clone`` / ``git fetch`` step enables ``network=True``; every
    subsequent command from the agents runs with ``network=False`` by default.
    """

    def __init__(self, inner: Sandbox) -> None:
        self._inner = inner

    def prepare(self, repo: str, ref: str) -> Workspace:
        safe_repo = _validate_repo(repo)
        safe_ref = _validate_ref(ref)
        if safe_ref.startswith("-"):
            raise ValueError(f"Invalid git ref: {ref!r}")
        ws = self._inner.prepare(safe_repo, safe_ref)
        url = shlex.quote(f"https://github.com/{safe_repo}.git")
        q_ref = shlex.quote(safe_ref)
        # Skip cloning if the sandbox backend (e.g. remote_microvm) already cloned the repo.
        clone_cmd = (
            f"if [ ! -d .git ]; then "
            f"git init -q && git remote add origin {url} "
            f"&& git fetch --depth=50 origin {q_ref} "
            f"&& git checkout -q FETCH_HEAD; "
            f"fi"
        )
        res = self._inner.run(["sh", "-c", clone_cmd], timeout=300, network=True)
        if res.exit_code != 0:
            self._inner.destroy()
            raise RuntimeError(
                f"Failed to clone {safe_repo}@{safe_ref}: {res.stderr or res.stdout}"
            )
        return ws

    def run(self, cmd: list[str], timeout: int, *, network: bool = False) -> RunResult:
        return self._inner.run(cmd, timeout, network=network)

    def read_file(self, path: str) -> bytes:
        return self._inner.read_file(path)

    def write_file(self, path: str, data: bytes) -> None:
        self._inner.write_file(path, data)

    def destroy(self) -> None:
        self._inner.destroy()


def _cmd_run(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    docker_client: Any | None = None
    if settings.sandbox.backend in {"gvisor", "docker_vm"}:
        import docker

        docker_client = docker.from_env()
        if settings.sandbox.backend == "gvisor":
            _assert_gvisor_available(docker_client)

    base_factory = build_sandbox_factory(settings.sandbox, docker_client=docker_client)
    instances = load_instances(args.slice)
    store = InMemoryStore()

    def run_one(instance: Instance) -> RunOutcome:
        def sandbox_factory() -> Sandbox:
            return CloningSandbox(base_factory())

        agents_cfg = settings.agents
        agents = Agents(
            triage=RuleBasedTriageAgent(_DEFAULT_TAXONOMY),
            reproduction=ReproductionAgent(
                InstanceReproSynthesizer(instance),
                settings.reproduction.n_runs,
                detector=SandboxLanguageDetector(),
            ),
            bisection=GitBisectionAgent(
                max_skip_ratio=settings.bisection.max_skip_ratio,
                probe=SandboxRegressionProbe(),
            ),
            localize=LLMLocalizeAgent(
                build_llm_client(agents_cfg.fix),
                ProfileCoverageCollector(),
            ),
            fix=LLMFixAgent(
                build_llm_client(agents_cfg.fix),
                build_llm_client(agents_cfg.selection),
                k=settings.fix.k,
                max_repair_turns=settings.fix.max_repair_turns,
                max_context_chars=settings.fix.max_context_chars,
            ),
            validation=ValidationAgent(LLMReviewer(build_llm_client(agents_cfg.reviewer))),
        )
        orch = Orchestrator(
            agents=agents,
            sandbox_factory=sandbox_factory,
            store=store,
            publisher=LocalDraftPRPublisher(),
            threshold=settings.confidence.threshold,
            gate_config=GateConfig(),
        )
        return orch.run(to_bug_report(instance))

    def scorer(instance: Instance, outcome: RunOutcome) -> bool:
        patch = outcome.selected_patch
        return bool(patch and patch.repro_passed and patch.regression_free)

    report = run_slice(instances, run_one, scorer)
    write_results_jsonl(report.results, args.out)
    summarize_args = argparse.Namespace(
        results=args.out,
        summary_out=args.summary_out,
        svg_out=args.svg_out,
        min_precision=args.min_precision,
    )
    return _cmd_summarize(summarize_args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.eval.cli",
        description="Reproducible SWE-bench Verified slice generator, runner, and calibrator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_slice = sub.add_parser("slice", help="Create a deterministic repo-stratified slice.")
    p_slice.add_argument("--input", default="", help="Local SWE-bench JSONL input path.")
    p_slice.add_argument(
        "--hf-dataset",
        default="",
        help="Public HuggingFace dataset id (e.g. princeton-nlp/SWE-bench_Verified).",
    )
    p_slice.add_argument("--n", type=int, default=40, help="Number of instances to sample.")
    p_slice.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_slice.add_argument(
        "--manifest-out",
        default="docs/benchmarks/swebench_verified_slice.json",
        help="Path to write slice manifest JSON.",
    )
    p_slice.add_argument("--jsonl-out", default="", help="Optional path to write sampled JSONL.")
    p_slice.set_defaults(func=_cmd_slice)

    p_run = sub.add_parser("run", help="Run evaluation slice inside gVisor sandboxes.")
    p_run.add_argument("--slice", required=True, help="Input slice JSONL path.")
    p_run.add_argument("--config", default="app/config/default.yaml", help="Settings YAML path.")
    p_run.add_argument("--out", default="docs/benchmarks/results.jsonl", help="Output JSONL path.")
    p_run.add_argument(
        "--summary-out",
        default="docs/benchmarks/SUMMARY.md",
        help="Output Markdown summary path.",
    )
    p_run.add_argument(
        "--svg-out",
        default="docs/benchmarks/calibration.svg",
        help="Output SVG calibration plot path.",
    )
    p_run.add_argument("--min-precision", type=float, default=0.90)
    p_run.set_defaults(func=_cmd_run)

    p_sum = sub.add_parser("summarize", help="Generate SUMMARY.md and calibration.svg from JSONL.")
    p_sum.add_argument("--results", required=True, help="Logged results JSONL path.")
    p_sum.add_argument("--summary-out", default="docs/benchmarks/SUMMARY.md")
    p_sum.add_argument("--svg-out", default="docs/benchmarks/calibration.svg")
    p_sum.add_argument("--min-precision", type=float, default=0.90)
    p_sum.set_defaults(func=_cmd_summarize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    fn = args.func
    return int(fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
