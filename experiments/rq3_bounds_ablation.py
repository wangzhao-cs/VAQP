"""R3.1 — Bound method ablation on FILTER + GROUPBY."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List

import numpy as np

from vaqp.data import keyword_predicate_label_fn, make_review_workload, make_sentiment_workload, sentiment_label_fn
from vaqp.estimators import BoundMethod, vaqp_count, vaqp_groupby
from vaqp.llm import MockLLMClient


@dataclass
class Row:
    operator: str
    bound_method: str
    sample_size: int
    n_trials: int
    confidence: float
    coverage: float
    mean_ci_width: float


def main() -> None:
    parser = argparse.ArgumentParser(description="R3.1 bound method ablation")
    parser.add_argument("--n_documents", type=int, default=2000)
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "r3_bounds.csv"))
    args = parser.parse_args()

    bms = [BoundMethod.HOEFFDING, BoundMethod.EMPIRICAL_BERNSTEIN, BoundMethod.CLOPPER_PEARSON]
    sample_sizes = [50, 100, 200, 500]
    rows: List[Row] = []

    # FILTER
    wl = make_review_workload(n_documents=args.n_documents, target_proportion=0.3, seed=args.seed)
    llm = MockLLMClient(label_fn=keyword_predicate_label_fn(wl.keywords))
    truth = wl.true_count

    for bm in bms:
        for ns in sample_sizes:
            n_cov = 0
            widths = []
            for t in range(args.n_trials):
                est = vaqp_count(
                    population=wl.documents,
                    predicate=wl.predicate,
                    llm=llm,
                    sample_size=ns,
                    confidence=0.95,
                    bound_method=bm,
                    rng=np.random.default_rng(args.seed + t),
                )
                if est.covers(truth):
                    n_cov += 1
                widths.append(est.ci_width)
            row = Row(
                operator="FILTER",
                bound_method=bm.name,
                sample_size=ns,
                n_trials=args.n_trials,
                confidence=0.95,
                coverage=n_cov / args.n_trials,
                mean_ci_width=float(np.mean(widths)),
            )
            rows.append(row)
            print(f"FILTER  {bm.name:<22} n={ns:>4} cov={row.coverage:.3f} width={row.mean_ci_width:.1f}")

    # GROUPBY
    wl_g = make_sentiment_workload(n_documents=args.n_documents, seed=args.seed)
    llm_g = MockLLMClient(label_fn=lambda _p, _d: False, classify_fn=sentiment_label_fn(wl_g))
    gt = {c: float(v) for c, v in wl_g.true_counts.items()}

    for bm in bms:
        for ns in sample_sizes:
            n_cov = 0
            widths = []
            for t in range(args.n_trials):
                est = vaqp_groupby(
                    population=wl_g.documents,
                    predicate=wl_g.predicate,
                    classes=list(wl_g.classes),
                    llm=llm_g,
                    sample_size=ns,
                    confidence=0.95,
                    bound_method=bm,
                    rng=np.random.default_rng(args.seed + t),
                )
                if est.covers(gt):
                    n_cov += 1
                widths.append(sum(hi - lo for lo, hi in est.ci.values()))
            row = Row(
                operator="GROUPBY",
                bound_method=bm.name,
                sample_size=ns,
                n_trials=args.n_trials,
                confidence=0.95,
                coverage=n_cov / args.n_trials,
                mean_ci_width=float(np.mean(widths)),
            )
            rows.append(row)
            print(f"GROUPBY {bm.name:<22} n={ns:>4} cov={row.coverage:.3f} width={row.mean_ci_width:.1f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        for row in rows:
            writer.writerow({f.name: getattr(row, f.name) for f in fields(Row)})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
