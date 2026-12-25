"""Benchmark summary Markdown and calibration SVG chart generators.

Pure offline functions over logged :class:`EvalResult` artifacts — never invents
or extrapolates data.
"""

from __future__ import annotations

import statistics
from collections import Counter

from app.eval.metrics import (
    LabeledScore,
    SweepPoint,
    pick_operating_point,
    resolve_rate_by_bisection_prior,
    threshold_sweep,
)
from app.eval.runner import EvalResult

DEFAULT_THRESHOLDS: list[float] = [round(i * 0.05, 2) for i in range(6, 20)]  # 0.30..0.95


def failure_mode_breakdown(results: list[EvalResult]) -> dict[str, int]:
    """Categorize every instance into its terminal outcome / failure mode."""
    counts: Counter[str] = Counter()
    for r in results:
        if r.resolved:
            counts["resolved"] += 1
        elif r.status == "draft_pr":
            counts["draft_pr_unresolved"] += 1
        elif r.status == "crashed":
            counts["crashed"] += 1
        else:
            counts[r.escalation_reason or "escalated_unknown"] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def render_calibration_svg(sweep: list[SweepPoint], *, operating_point: float) -> str:
    """Render a standalone SVG plot of autofix precision & recall vs threshold."""
    width, height = 680, 380
    pad_l, pad_r, pad_t, pad_b = 64, 32, 42, 54
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_px(t: float) -> float:
        return pad_l + max(0.0, min(1.0, t)) * plot_w

    def y_px(v: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, v))) * plot_h

    ordered = sorted(sweep, key=lambda p: p.threshold)
    prec_pts = " ".join(f"{x_px(p.threshold):.1f},{y_px(p.precision):.1f}" for p in ordered)
    rec_pts = " ".join(f"{x_px(p.threshold):.1f},{y_px(p.recall):.1f}" for p in ordered)
    op_x = x_px(operating_point)

    grid_lines: list[str] = []
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = y_px(tick)
        gx = x_px(tick)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{pad_l - 10}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{tick:.1f}</text>'
        )
        grid_lines.append(
            f'<text x="{gx:.1f}" y="{height - pad_b + 18}" text-anchor="middle" '
            f'font-size="11" fill="#4b5563">{tick:.1f}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="system-ui, -apple-system, sans-serif">\n'
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>\n'
        f'  <text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="15" '
        'font-weight="600" fill="#111827">'
        "Confidence Gate Calibration (Precision vs Recall)</text>\n"
        + "\n".join(f"  {line}" for line in grid_lines)
        + "\n"
        f'  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#374151"/>\n'
        f'  <line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" '
        'stroke="#374151"/>\n'
        f'  <line x1="{op_x:.1f}" y1="{pad_t}" x2="{op_x:.1f}" y2="{height - pad_b}" '
        'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>\n'
        f'  <text x="{op_x + 6:.1f}" y="{pad_t + 14}" font-size="11" fill="#dc2626">'
        f"Operating point: {operating_point:.2f}</text>\n"
        f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{prec_pts}"/>\n'
        f'  <polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="{rec_pts}"/>\n'
        f'  <text x="{width / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        'font-size="12" fill="#374151">Confidence Threshold</text>\n'
        f'  <text x="18" y="{height / 2:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#374151" transform="rotate(-90 18 {height / 2:.1f})">Score</text>\n'
        f'  <rect x="{width - 175}" y="{pad_t + 26}" width="132" height="44" rx="4" '
        'fill="#f9fafb" stroke="#d1d5db"/>\n'
        f'  <line x1="{width - 165}" y1="{pad_t + 42}" x2="{width - 143}" y2="{pad_t + 42}" '
        'stroke="#2563eb" stroke-width="2.5"/>\n'
        f'  <text x="{width - 137}" y="{pad_t + 46}" font-size="11" fill="#111827">'
        "Precision</text>\n"
        f'  <line x1="{width - 165}" y1="{pad_t + 58}" x2="{width - 143}" y2="{pad_t + 58}" '
        'stroke="#16a34a" stroke-width="2.5"/>\n'
        f'  <text x="{width - 137}" y="{pad_t + 62}" font-size="11" fill="#111827">'
        "Recall</text>\n"
        "</svg>\n"
    )


def render_summary_markdown(
    results: list[EvalResult],
    *,
    min_precision: float = 0.90,
    thresholds: list[float] | None = None,
) -> str:
    """Render a complete Markdown benchmark summary from logged eval results."""
    n = len(results)
    if n == 0:
        return "# Evaluation Summary\n\nNo evaluation instances recorded.\n"

    resolved_n = sum(1 for r in results if r.resolved)
    repro_n = sum(1 for r in results if r.reproduced)
    applied_n = sum(1 for r in results if r.patch_applied)
    draft_n = sum(1 for r in results if r.status == "draft_pr")
    esc_n = sum(1 for r in results if r.status == "escalated")
    crashed_n = sum(1 for r in results if r.status == "crashed")
    median_s = statistics.median(r.duration_s for r in results)
    total_tokens = sum(r.tokens for r in results)
    total_cost = sum(r.cost_usd for r in results)
    cost_per_run = total_cost / n
    cost_per_resolved = (total_cost / resolved_n) if resolved_n else None

    split = resolve_rate_by_bisection_prior([(r.resolved, r.had_bisection_prior) for r in results])
    scored = [
        LabeledScore(composite=r.confidence, correct=r.resolved)
        for r in results
        if r.confidence is not None
    ]
    sweep = threshold_sweep(scored, thresholds or DEFAULT_THRESHOLDS)
    op = pick_operating_point(sweep, min_precision=min_precision) if sweep else 0.7
    modes = failure_mode_breakdown(results)

    cost_resolved_str = f"${cost_per_resolved:.4f}" if cost_per_resolved is not None else "n/a"

    lines = [
        "# SWE-bench Verified Evaluation Summary",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Instances evaluated | {n} |",
        f"| Repro rate | {repro_n}/{n} ({100.0 * repro_n / n:.1f}%) |",
        f"| Patch apply rate | {applied_n}/{n} ({100.0 * applied_n / n:.1f}%) |",
        f"| Draft PR rate | {draft_n}/{n} ({100.0 * draft_n / n:.1f}%) |",
        f"| Escalated | {esc_n}/{n} ({100.0 * esc_n / n:.1f}%) |",
        f"| Crashed | {crashed_n}/{n} |",
        f"| Resolve rate (`pass@1`) | {resolved_n}/{n} ({100.0 * resolved_n / n:.1f}%) |",
        f"| Median duration | {median_s:.1f}s |",
        f"| Mean tokens / run | {total_tokens / n:,.0f} |",
        f"| Mean cost / run | ${cost_per_run:.4f} |",
        f"| Cost per resolved bug | {cost_resolved_str} |",
        "",
        "## Resolve Rate by Bisection Prior",
        "",
        "| Cohort | Count | Resolve Rate |",
        "| --- | ---: | ---: |",
        f"| With conclusive bisection prior | {split.n_with_prior} "
        f"| {100.0 * split.with_prior:.1f}% |",
        f"| Without bisection prior | {split.n_without_prior} "
        f"| {100.0 * split.without_prior:.1f}% |",
        "",
        f"## Confidence Gate Threshold Sweep "
        f"(operating point: `{op:.2f}` at min precision `{min_precision:.2f}`)",
        "",
        "| Threshold | Autofix Precision | Autofix Recall | Draft PRs | Escalated |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in sweep:
        lines.append(
            f"| {p.threshold:.2f} | {100.0 * p.precision:.1f}% | {100.0 * p.recall:.1f}% "
            f"| {p.autofixed} | {p.escalated} |"
        )

    lines.extend(
        [
            "",
            "## Failure-Mode Taxonomy",
            "",
            "| Outcome / Reason | Count | Share |",
            "| --- | ---: | ---: |",
        ]
    )
    for mode, count in modes.items():
        lines.append(f"| `{mode}` | {count} | {100.0 * count / n:.1f}% |")

    return "\n".join(lines) + "\n"
