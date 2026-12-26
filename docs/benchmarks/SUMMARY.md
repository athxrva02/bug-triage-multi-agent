# SWE-bench Verified Evaluation Summary

## Headline Metrics

| Metric | Value |
| --- | ---: |
| Instances evaluated | 10 |
| Repro rate | 10/10 (100.0%) |
| Patch apply rate | 4/10 (40.0%) |
| Draft PR rate | 0/10 (0.0%) |
| Escalated | 10/10 (100.0%) |
| Crashed | 0/10 |
| Resolve rate (`pass@1`) | 0/10 (0.0%) |
| Median duration | 69.7s |
| Mean tokens / run | 13,900 |
| Mean cost / run | $0.0000 |
| Cost per resolved bug | n/a |

## Resolve Rate by Bisection Prior

| Cohort | Count | Resolve Rate |
| --- | ---: | ---: |
| With conclusive bisection prior | 0 | 0.0% |
| Without bisection prior | 10 | 0.0% |

## Confidence Gate Threshold Sweep (operating point: `0.85` at min precision `0.90`)

| Threshold | Autofix Precision | Autofix Recall | Draft PRs | Escalated |
| ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.0% | 0.0% | 4 | 0 |
| 0.35 | 0.0% | 0.0% | 4 | 0 |
| 0.40 | 0.0% | 0.0% | 4 | 0 |
| 0.45 | 0.0% | 0.0% | 3 | 1 |
| 0.50 | 0.0% | 0.0% | 3 | 1 |
| 0.55 | 0.0% | 0.0% | 3 | 1 |
| 0.60 | 0.0% | 0.0% | 3 | 1 |
| 0.65 | 0.0% | 0.0% | 3 | 1 |
| 0.70 | 0.0% | 0.0% | 3 | 1 |
| 0.75 | 0.0% | 0.0% | 2 | 2 |
| 0.80 | 0.0% | 0.0% | 2 | 2 |
| 0.85 | 100.0% | 0.0% | 0 | 4 |
| 0.90 | 100.0% | 0.0% | 0 | 4 |
| 0.95 | 100.0% | 0.0% | 0 | 4 |

## Failure-Mode Taxonomy

| Outcome / Reason | Count | Share |
| --- | ---: | ---: |
| `no_candidate` | 6 | 60.0% |
| `gate_failed:repro_after_patch,regression` | 3 | 30.0% |
| `gate_failed:regression` | 1 | 10.0% |
