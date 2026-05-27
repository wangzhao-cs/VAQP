"""M1 KPI experiment: empirical CI coverage for ``vaqp_count``.

Runs ``T`` independent sampling trials on each workload in
``vaqp.data.workload_zoo``. For each trial we sample ``n`` documents,
compute a 95% CI via three bound methods, and check whether the CI
covers the (known) true count. We report:

* coverage_rate — fraction of trials whose CI covers the truth;
  the M1 KPI is ``coverage_rate >= 0.90`` for nominal 0.95 CIs.
* mean_ci_width — average width of the CI in count units.
* relative_ci_width — average width as a fraction of the population size.

We also include an audit run with a *correct* oracle (audits must
overwhelmingly verdict SAFE) and one with a *noisy* cheap LLM (audits
must overwhelmingly verdict UNSAFE) — sanity-checking the C3 verifier.

Run from the repo root with::

    python -m experiments.m1_count_coverage

It writes ``experiments/results/m1_coverage.csv`` and prints the headline
table to stdout.
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import keyword_predicate_label_fn, make_review_workload
from vaqp.data.workload import SyntheticWorkload, workload_zoo
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import CachedLLMClient, MockLLMClient, NoisyMockLLMClient


@dataclass
class TrialOutcome:
    workload: str
    bound_method: str
    sample_size: int
    confidence: float
    n_trials: int
    coverage_rate: float
    mean_ci_width: float
    relative_ci_width: float
    mean_point_relative_error: float


def _run_coverage_block(
    workload: SyntheticWorkload,
    bound_method: BoundMethod,
    sample_size: int,
    confidence: float,
    n_trials: int,
    workload_name: str,
    base_seed: int,
) -> TrialOutcome:
    label_fn = keyword_predicate_label_fn(workload.keywords)
    base_llm = MockLLMClient(label_fn=label_fn)
    # Wrap with cache so the LLM is queried at most |D| times across all trials.
    cached_llm = CachedLLMClient(inner=base_llm)

    n_covered = 0
    ci_widths: List[float] = []
    rel_errors: List[float] = []

    desc = f"{workload_name:<18} {bound_method.value:<22} n={sample_size}"
    iterator = tqdm(range(n_trials), desc=desc, leave=False)
    for trial in iterator:
        rng = np.random.default_rng(base_seed + trial)
        est = vaqp_count(
            population=workload.documents,
            predicate=workload.predicate,
            llm=cached_llm,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=bound_method,
            rng=rng,
        )
        if est.covers(workload.true_count):
            n_covered += 1
        ci_widths.append(est.ci_width)
        rel_errors.append(abs(est.point - workload.true_count) / max(1, workload.true_count))

    coverage_rate = n_covered / n_trials
    mean_width = float(np.mean(ci_widths))
    rel_width = mean_width / workload.true_count if workload.true_count else float("nan")
    mean_rel_err = float(np.mean(rel_errors))

    return TrialOutcome(
        workload=workload_name,
        bound_method=bound_method.value,
        sample_size=sample_size,
        confidence=confidence,
        n_trials=n_trials,
        coverage_rate=coverage_rate,
        mean_ci_width=mean_width,
        relative_ci_width=rel_width,
        mean_point_relative_error=mean_rel_err,
    )


def _audit_sanity_checks(
    workload: SyntheticWorkload,
    sample_size: int,
    confidence: float,
    n_trials: int,
    base_seed: int,
) -> Dict[str, float]:
    """Run the audit verifier on (correct LLM, noisy LLM) pairs.

    Reports the fraction of SAFE verdicts in each setting.
    """
    label_fn = keyword_predicate_label_fn(workload.keywords)
    audit_config = AuditConfig(
        audit_fraction=0.2,
        min_agreement_lower=0.85,
        audit_alpha=0.05,
    )

    # Setting 1: cheap LLM is correct, oracle is correct => SAFE almost always.
    correct_cheap = MockLLMClient(label_fn=label_fn)
    correct_oracle = MockLLMClient(label_fn=label_fn)
    n_safe_correct = 0
    for trial in tqdm(range(n_trials), desc="audit/correct", leave=False):
        rng = np.random.default_rng(base_seed + 1_000 + trial)
        est = vaqp_count(
            population=workload.documents,
            predicate=workload.predicate,
            llm=correct_cheap,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=rng,
            oracle=correct_oracle,
            audit_config=audit_config,
        )
        if est.audit_report and est.audit_report.verdict is AuditVerdict.SAFE:
            n_safe_correct += 1

    # Setting 2: cheap LLM has 30% label-flip noise => SAFE almost never.
    noisy_cheap = NoisyMockLLMClient(
        label_fn=label_fn, flip_prob=0.30, rng=np.random.default_rng(123)
    )
    n_safe_noisy = 0
    for trial in tqdm(range(n_trials), desc="audit/noisy", leave=False):
        rng = np.random.default_rng(base_seed + 2_000 + trial)
        est = vaqp_count(
            population=workload.documents,
            predicate=workload.predicate,
            llm=noisy_cheap,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=rng,
            oracle=correct_oracle,
            audit_config=audit_config,
        )
        if est.audit_report and est.audit_report.verdict is AuditVerdict.SAFE:
            n_safe_noisy += 1

    return {
        "audit_safe_rate_correct_llm": n_safe_correct / n_trials,
        "audit_safe_rate_noisy_llm": n_safe_noisy / n_trials,
    }


def _print_table(rows: List[TrialOutcome]) -> None:
    headers = (
        "workload",
        "bound_method",
        "n",
        "trials",
        "coverage",
        "mean_width",
        "rel_width",
        "rel_err",
    )
    widths = (18, 22, 6, 8, 10, 12, 10, 10)
    line = " ".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        r.workload,
                        r.bound_method,
                        r.sample_size,
                        r.n_trials,
                        f"{r.coverage_rate:.3f}",
                        f"{r.mean_ci_width:.2f}",
                        f"{r.relative_ci_width:.4f}",
                        f"{r.mean_point_relative_error:.4f}",
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[TrialOutcome], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "workload",
                "bound_method",
                "sample_size",
                "confidence",
                "n_trials",
                "coverage_rate",
                "mean_ci_width",
                "relative_ci_width",
                "mean_point_relative_error",
            )
        )
        for r in rows:
            writer.writerow(
                (
                    r.workload,
                    r.bound_method,
                    r.sample_size,
                    r.confidence,
                    r.n_trials,
                    r.coverage_rate,
                    r.mean_ci_width,
                    r.relative_ci_width,
                    r.mean_point_relative_error,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=500)
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=[200, 500])
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).parent / "results" / "m1_coverage.csv"),
    )
    args = parser.parse_args()

    workloads = workload_zoo(seed=args.seed)

    bound_methods = [
        BoundMethod.HOEFFDING,
        BoundMethod.EMPIRICAL_BERNSTEIN,
        BoundMethod.CLOPPER_PEARSON,
    ]

    rows: List[TrialOutcome] = []
    for name, wl in workloads.items():
        for n in args.sample_sizes:
            if n > len(wl):
                continue
            for bm in bound_methods:
                outcome = _run_coverage_block(
                    workload=wl,
                    bound_method=bm,
                    sample_size=n,
                    confidence=args.confidence,
                    n_trials=args.n_trials,
                    workload_name=name,
                    base_seed=args.seed,
                )
                rows.append(outcome)

    _print_table(rows)
    _write_csv(rows, Path(args.out))

    # --- Audit sanity checks (uses the balanced workload only). -----------
    print("\n=== Audit sanity checks (balanced workload, n=500) ===")
    sanity_wl = workloads["balanced_p=0.50"]
    audit_stats = _audit_sanity_checks(
        workload=sanity_wl,
        sample_size=500,
        confidence=args.confidence,
        n_trials=min(200, args.n_trials),
        base_seed=args.seed,
    )
    for k, v in audit_stats.items():
        print(f"  {k:<32} {v:.3f}")

    # --- Headline KPI ----------------------------------------------------
    eb_rows = [r for r in rows if r.bound_method == BoundMethod.EMPIRICAL_BERNSTEIN.value]
    coverage_min = min(r.coverage_rate for r in eb_rows)
    print("\n=== M1 KPI (Empirical Bernstein) ===")
    print(f"  Worst-case coverage across workloads x sample sizes: {coverage_min:.3f}")
    print(f"  Target (from the VAQP paper Appendix B):                  >= 0.90")
    if coverage_min >= 0.90:
        print("  STATUS: PASS")
    else:
        print("  STATUS: FAIL")


if __name__ == "__main__":
    main()
