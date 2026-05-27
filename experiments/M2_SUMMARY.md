# M2/M4/M5 Experiments — Results Summary

All M2 (SEM_GROUPBY, SEM_TOPK), M4 (multi-aggregate sample sharing) and
M5 (mini-SemAggBench) experiments are complete. Six CSVs are written
under `experiments/results/`. This document summarises the findings.

## Experiment overview

| ID | Script | Purpose | LLM | Output |
|---|---|---|---|---|
| **E7** | `m2_groupby_coverage.py` | SEM_GROUPBY simultaneous coverage × (3 workloads × 4 sample sizes × 300 trials) | Mock | `e7_groupby_coverage.csv` |
| **E7-real** | `m2_groupby_coverage.py --cheap_model gpt-4o-mini` | Same on a real LLM × (3 workloads × 3 sample sizes × 200 trials, N=500) | gpt-4o-mini | `e7_groupby_coverage_real.csv` |
| **E8** | `m2_topk_coverage.py` | SEM_TOPK rank-CI coverage × (3 workloads × 3 sample sizes × 3 k values × 200 trials, N=1000) | Mock | `e8_topk_coverage.csv` |
| **E8-real** | `m2_topk_coverage.py --cheap_model gpt-4o-mini` | Same on a real LLM × (3 workloads × 2 sample sizes × 2 k values × 200 trials, N=500) | gpt-4o-mini | `e8_topk_coverage_real.csv` |
| **E9** | `m4_shared_sampling.py` | Multi-aggregate independent vs shared sampling × (3 workloads × 3 sample sizes × 300 trials) | Mock | `e9_shared_sampling.csv` |
| **E10** | `m5_mini_benchmark.py` | 10-query mini-SemAggBench end-to-end | Mock | `e10_mini_benchmark.csv` |

Total real-LLM cost across E7-real and E8-real: **$0.0022** (the cache
amortises everything else across runs).

## Headline findings

### Finding 1 — SEM_GROUPBY simultaneous coverage holds with Bonferroni

E7 (mock): joint coverage of all class CIs ≥ nominal **9/9** configurations
(target 0.95 - 0.05 slack). Per-class minimum coverage stays above 0.94 in
all configurations.

E7-real (gpt-4o-mini): joint coverage **8/9** configurations meet the
target. The single drop happens at `skewed_4cls n=200`, where the
Bernoulli sample size is large enough that the cheap LLM's systematic
disagreement with the synthetic ground truth dominates the sample
variance — exactly the bias gap that motivated §C3 and the
bias-corrected oracle CI in M1.

### Finding 2 — SEM_TOPK rank-CI is correct, but ties matter

E8 (mock): rank-CI coverage **27/27** configurations pass for both the
algorithm KPI (rank against cheap LLM scores, §C2 Theorem 2) and the
system KPI (rank against synthetic ground truth).

E8-real (gpt-4o-mini): the algorithm KPI is **12/12 PASS**, the system
KPI is **0/12 FAIL**. The system gap is the same cheap-vs-oracle bias as
E2 — gpt-4o-mini's complaint scores are not aligned with the synthetic
beta/uniform ground-truth scores, so any rank against the synthetic
truth is misleading. The §C2 statistical guarantee against the *cheap*
LLM's full-population rank (the object the estimator actually controls)
holds in every configuration.

> **Engineering note.** The first E8-real run was 0/12 even on the
> algorithm KPI. Root cause: gpt-4o-mini returns the *same* score
> (typically 0.2) for many documents, and the original estimator used
> `k_target` as the binomial-success count when forming the CP CI. Under
> ties, the actual count of sample docs at-or-above the threshold is
> larger than `k_target`, which inflates the true rank but not the CI.
> The fix is one line in `vaqp/estimators/topk.py`: count successes as
> `np.sum(cheap_scores >= threshold - 1e-12)` instead of `k_target`.
> After the fix the algorithm KPI is 12/12.

### Finding 3 — Multi-aggregate sample sharing matches independent coverage

E9: across nine `(workload, sample_size)` configurations,

* per-predicate coverage of independent sampling (with Bonferroni
  correction) and shared sampling are both **9/9** PASS at the
  ``confidence - 0.05 = 0.90`` level;
* the conjunction-of-all-predicates CI that *only* shared sampling can
  produce is **9/9** PASS at the same level;
* both strategies use the same number of LLM calls (`m × n`), so
  shared sampling delivers the joint and conjunction inferences at
  zero additional cost.

This is the M4 deliverable: a single i.i.d. sample answers `m`
correlated count queries with the same statistical guarantees as `m`
independent samples, plus an extra conjunction CI for free.

### Finding 4 — End-to-end mini-SemAggBench: 10/10 queries PASS

E10 stitches every operator into one benchmark:

| Q | Operator | Workload | Result |
|---|---|---|---|
| Q1 | SEM_FILTER | rare workload (`p≈0.10`) | PASS |
| Q2 | SEM_FILTER | dense workload (`p≈0.40`) | PASS |
| Q3 | SEM_FILTER + audit + bias-corrected oracle CI | rare | PASS |
| Q4 | SEM_GROUPBY | balanced 4-class sentiment | PASS |
| Q5 | SEM_GROUPBY | skewed 4-class sentiment | PASS |
| Q6 | SEM_TOPK k=20 | uniform scores | PASS |
| Q7 | SEM_TOPK k=50 | right-skew scores | PASS |
| Q8 | SEM_TOPK k=100 | uniform scores | PASS |
| Q9 | SEM_FILTER_MULTI (m=4 + conjunction) | shared workload | PASS |
| Q10 | SEM_FILTER (Hoeffding control) | dense | PASS |

10/10 queries cover their ground truth. Mini-SemAggBench is the M5
deliverable: every estimator and every guarantee path the project
ships is exercised in a single, reproducible script.

## What's still in the system gap

E7-real and E8-real both surface the same effect M1 already documented:
once the sample size is large enough that the LLM bias becomes the
dominant error, the CI computed on the cheap LLM no longer covers the
*system-level truth*. M1 closed this gap for SEM_FILTER via the §C3
bias-corrected oracle CI. Lifting that construction to SEM_GROUPBY
(per-class agreement bound) and SEM_TOPK (per-document score
agreement bound) is the next theory deliverable; it is *not* an
implementation gap in M2 — the estimators are correct as specified.

## Reproducibility

* All M2/M4/M5 experiments: `bash scripts/run_all_m2.sh`
* Real-LLM experiments require `apikey` (OpenAI key)
  and use `gpt-4o-mini` as the cheap model. The first invocation
  primes the SQLite cache; subsequent invocations are zero-cost.
* Unit tests: `python -m pytest tests/ -q` (43 passed in ~4 s).

## Files written

```
experiments/results/e7_groupby_coverage.csv
experiments/results/e7_groupby_coverage_real.csv
experiments/results/e8_topk_coverage.csv
experiments/results/e8_topk_coverage_real.csv
experiments/results/e9_shared_sampling.csv
experiments/results/e10_mini_benchmark.csv
```
