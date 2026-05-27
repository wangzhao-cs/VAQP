"""R6.1 — Stress test: VAQP graceful degradation vs baseline silent failure.

Simulates a degraded cheap LLM (NoisyMockLLMClient with varying flip_prob)
and compares:
  - VAQP (with audit): detects degradation, widens CI or flags UNSAFE
  - Naive baseline: silently returns a CI that may not cover truth
  - ABae baseline: bootstrap CI may also silently fail

Reports: coverage, SAFE rate, CI width under noise.
Outputs: r6_stress.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List

import numpy as np

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import keyword_predicate_label_fn, make_review_workload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.baselines.naive import naive_count
from vaqp.baselines.abae import abae_count
from vaqp.llm import MockLLMClient, NoisyMockLLMClient


@dataclass
class Row:
    flip_prob: float
    method: str
    sample_size: int
    n_trials: int
    gt_count: int
    coverage_vs_gt: float
    coverage_vs_noisy_full: float
    mean_ci_width: float
    audit_safe_rate: float
    mean_agreement_lower: float


def main() -> None:
    parser = argparse.ArgumentParser(description="R6.1 stress test")
    parser.add_argument("--n_documents", type=int, default=2000)
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--sample_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "r6_stress.csv"))
    args = parser.parse_args()

    wl = make_review_workload(n_documents=args.n_documents, target_proportion=0.30, seed=args.seed)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    oracle = MockLLMClient(label_fn=label_fn)
    gt_count = wl.true_count

    flip_probs = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    rows: List[Row] = []

    for fp in flip_probs:
        # Expected noisy full-data count: E[noisy] = gt*(1-fp) + (N-gt)*fp
        N_docs = len(wl.documents)
        noisy_full_expected = gt_count * (1.0 - fp) + (N_docs - gt_count) * fp

        audit_cfg = AuditConfig(audit_fraction=0.20, min_agreement_lower=0.85, audit_alpha=0.05)

        for method_name in ["VAQP", "Naive", "ABae"]:
            n_cov_gt = 0
            n_cov_noisy = 0
            n_safe = 0
            widths = []

            agreement_lowers: List[float] = []

            for t in range(args.n_trials):
                rng = np.random.default_rng(args.seed + t + int(fp * 1000))
                # Fresh noisy client per trial so trials are independent
                noisy_rng = np.random.default_rng(args.seed + t * 100 + int(fp * 10000))
                cheap = NoisyMockLLMClient(label_fn=label_fn, flip_prob=fp, rng=noisy_rng)

                if method_name == "VAQP":
                    est = vaqp_count(
                        population=wl.documents, predicate=wl.predicate,
                        llm=cheap, sample_size=args.sample_size,
                        confidence=0.95,
                        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
                        rng=rng, oracle=oracle, audit_config=audit_cfg)
                    lo, hi = est.ci
                    w = est.ci_width
                    safe = (est.audit_report is not None
                            and est.audit_report.verdict is AuditVerdict.SAFE)
                    if safe:
                        n_safe += 1
                    if est.audit_report is not None:
                        agreement_lowers.append(est.audit_report.agreement_lower)
                elif method_name == "Naive":
                    est = naive_count(
                        population=wl.documents, predicate=wl.predicate,
                        llm=cheap, sample_size=args.sample_size,
                        confidence=0.95, rng=rng)
                    lo, hi = est.ci
                    w = est.ci_width
                elif method_name == "ABae":
                    est = abae_count(
                        population=wl.documents, predicate=wl.predicate,
                        llm=cheap, sample_size=args.sample_size,
                        confidence=0.95, rng=rng)
                    lo, hi = est.ci
                    w = est.ci_width

                if lo <= gt_count <= hi:
                    n_cov_gt += 1
                if lo <= noisy_full_expected <= hi:
                    n_cov_noisy += 1
                widths.append(w)

            row = Row(
                flip_prob=fp, method=method_name,
                sample_size=args.sample_size, n_trials=args.n_trials,
                gt_count=gt_count,
                coverage_vs_gt=n_cov_gt / args.n_trials,
                coverage_vs_noisy_full=n_cov_noisy / args.n_trials,
                mean_ci_width=float(np.mean(widths)),
                audit_safe_rate=n_safe / args.n_trials if method_name == "VAQP" else float("nan"),
                mean_agreement_lower=float(np.mean(agreement_lowers)) if agreement_lowers else float("nan"))
            rows.append(row)
            print(f"flip={fp:.2f} {method_name:<6} gt_cov={row.coverage_vs_gt:.3f} "
                  f"noisy_cov={row.coverage_vs_noisy_full:.3f} "
                  f"width={row.mean_ci_width:.1f}"
                  + (f" safe={row.audit_safe_rate:.2f} agr_lo={row.mean_agreement_lower:.3f}" if method_name == "VAQP" else ""))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[f.name for f in fields(Row)])
        w.writeheader()
        for r in rows:
            w.writerow({f.name: getattr(r, f.name) for f in fields(Row)})
    print(f"\n>>> Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
