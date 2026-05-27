"""R3.3 — Sample ratio n/N sweep on FILTER."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List

import numpy as np

from vaqp.data import keyword_predicate_label_fn, make_review_workload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import MockLLMClient


@dataclass
class Row:
    n_population: int
    sample_size: int
    sample_ratio: float
    n_trials: int
    confidence: float
    coverage: float
    mean_ci_width: float
    relative_ci_width: float


def main() -> None:
    parser = argparse.ArgumentParser(description="R3.3 sample ratio sweep")
    parser.add_argument("--n_documents", type=int, default=2000)
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "r3_sample_ratio.csv"))
    args = parser.parse_args()

    wl = make_review_workload(n_documents=args.n_documents, target_proportion=0.3, seed=args.seed)
    llm = MockLLMClient(label_fn=keyword_predicate_label_fn(wl.keywords))
    truth = wl.true_count

    ratios = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80]
    rows: List[Row] = []

    for ratio in ratios:
        ns = max(10, int(round(ratio * args.n_documents)))
        n_cov = 0
        widths = []
        for t in range(args.n_trials):
            est = vaqp_count(
                population=wl.documents,
                predicate=wl.predicate,
                llm=llm,
                sample_size=ns,
                confidence=0.95,
                bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
                rng=np.random.default_rng(args.seed + t),
            )
            if est.covers(truth):
                n_cov += 1
            widths.append(est.ci_width)
        row = Row(
            n_population=args.n_documents,
            sample_size=ns,
            sample_ratio=ns / args.n_documents,
            n_trials=args.n_trials,
            confidence=0.95,
            coverage=n_cov / args.n_trials,
            mean_ci_width=float(np.mean(widths)),
            relative_ci_width=float(np.mean(widths)) / truth,
        )
        rows.append(row)
        print(f"n/N={row.sample_ratio:.2f} n={ns:>4} cov={row.coverage:.3f} width={row.mean_ci_width:.1f}")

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
