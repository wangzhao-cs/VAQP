"""R3.4 — Number of classes K ablation for GROUPBY Bonferroni."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List

import numpy as np

from vaqp.data import CategoricalWorkload, sentiment_label_fn
from vaqp.estimators import BoundMethod, vaqp_groupby
from vaqp.llm import MockLLMClient


@dataclass
class Row:
    n_classes: int
    sample_size: int
    n_trials: int
    confidence: float
    joint_coverage: float
    mean_total_ci_width: float


def _make_uniform_k_class_workload(*, n_documents: int, n_classes: int, seed: int) -> CategoricalWorkload:
    rng = np.random.default_rng(seed)
    classes = tuple(f"class_{i}" for i in range(n_classes))
    counts = np.full(n_classes, n_documents // n_classes, dtype=int)
    counts[: n_documents % n_classes] += 1

    true_class_per_doc: List[str] = []
    for cls, count in zip(classes, counts):
        true_class_per_doc.extend([cls] * int(count))
    rng.shuffle(true_class_per_doc)

    documents = [
        f"Synthetic review #{i}: this document belongs to {cls}."
        for i, cls in enumerate(true_class_per_doc)
    ]
    true_counts = {cls: int(count) for cls, count in zip(classes, counts)}

    return CategoricalWorkload(
        documents=documents,
        predicate="classify the synthetic category of this review",
        classes=classes,
        true_class_per_doc=true_class_per_doc,
        true_counts=true_counts,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="R3.4 class-count ablation")
    parser.add_argument("--n_documents", type=int, default=2000)
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "r3_classes.csv"))
    args = parser.parse_args()

    rows: List[Row] = []
    for k in [2, 3, 4, 6, 8]:
        wl = _make_uniform_k_class_workload(n_documents=args.n_documents, n_classes=k, seed=args.seed + k)
        llm = MockLLMClient(label_fn=lambda _p, _d: False, classify_fn=sentiment_label_fn(wl))
        gt = {c: float(v) for c, v in wl.true_counts.items()}

        for ns in [100, 200, 500]:
            n_cov = 0
            widths = []
            for t in range(args.n_trials):
                est = vaqp_groupby(
                    population=wl.documents,
                    predicate=wl.predicate,
                    classes=list(wl.classes),
                    llm=llm,
                    sample_size=ns,
                    confidence=0.95,
                    bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
                    rng=np.random.default_rng(args.seed + t),
                )
                if est.covers(gt):
                    n_cov += 1
                widths.append(sum(hi - lo for lo, hi in est.ci.values()))
            row = Row(
                n_classes=k,
                sample_size=ns,
                n_trials=args.n_trials,
                confidence=0.95,
                joint_coverage=n_cov / args.n_trials,
                mean_total_ci_width=float(np.mean(widths)),
            )
            rows.append(row)
            print(f"K={k} n={ns:>4} cov={row.joint_coverage:.3f} width={row.mean_total_ci_width:.1f}")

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
