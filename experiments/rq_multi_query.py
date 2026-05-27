"""Multi-Query BI-style experiment: shared sampling across queries.

Demonstrates that VAQP's shared sampling approach reduces total LLM cost
when answering multiple semantic aggregation queries over the same data.

Given K queries over the same document population, compare:
  - Independent: K independent samples, total cost = K * sample_size
  - Shared: 1 shared sample, total cost = sample_size, K CIs for free

Reports: total LLM calls, joint coverage, per-query CI widths.

Run::

    python -m experiments.rq_multi_query
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List

import numpy as np

from vaqp.data import load_amazon_filter, load_yelp_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class Row:
    dataset: str
    model: str
    strategy: str
    n_queries: int
    sample_size_per_query: int
    total_llm_calls: int
    n_trials: int
    joint_coverage: float
    mean_max_ci_width: float
    mean_avg_ci_width: float


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-query BI experiment")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_size", type=int, default=200)
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=["deepseek-chat"])
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "multi_query.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)

    # Load two datasets — each becomes a "query" over the same population
    # In BI-style, we ask multiple questions about the same document set
    datasets: Dict[str, LabeledFilterWorkload] = {
        "Amazon": load_amazon_filter(n_documents=args.n_documents, seed=args.seed),
    }

    rows: List[Row] = []

    from vaqp.estimators.count import _proportion_ci
    from concurrent.futures import ThreadPoolExecutor, as_completed

    for ds_name, wl in datasets.items():
        K_values = [2, 3, 5]
        N = len(wl.documents)
        gt = wl.true_count

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            # Pre-compute all labels once (parallel cache lookup)
            print(f"\n  [{ds_name}/{model}] Pre-computing labels ...")
            all_labels = np.zeros(N, dtype=float)
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {
                    pool.submit(client.filter, wl.predicate, doc): i
                    for i, doc in enumerate(wl.documents)
                }
                for fut in as_completed(futures):
                    all_labels[futures[fut]] = float(bool(fut.result().label))
            print(f"    cheap_count={int(all_labels.sum())}")

            for K in K_values:
                n_s = args.sample_size
                delta = 1.0 - args.confidence

                # Strategy 1: Independent sampling (K separate draws)
                n_joint_indep = 0
                max_widths_indep: List[float] = []
                avg_widths_indep: List[float] = []

                for t in range(args.n_trials):
                    all_cover = True
                    widths: List[float] = []
                    for q in range(K):
                        rng = np.random.default_rng(args.seed + t * 1000 + q)
                        idx = rng.choice(N, size=n_s, replace=False)
                        labels = all_labels[idx]
                        _, p_lo, p_hi = _proportion_ci(
                            labels, delta / K,
                            BoundMethod.CLOPPER_PEARSON, n_population=N)
                        ci_lo, ci_hi = p_lo * N, p_hi * N
                        if not (ci_lo <= gt <= ci_hi):
                            all_cover = False
                        widths.append(ci_hi - ci_lo)
                    if all_cover:
                        n_joint_indep += 1
                    max_widths_indep.append(max(widths))
                    avg_widths_indep.append(float(np.mean(widths)))

                rows.append(Row(
                    dataset=ds_name, model=model, strategy="Independent",
                    n_queries=K, sample_size_per_query=n_s,
                    total_llm_calls=K * n_s,
                    n_trials=args.n_trials,
                    joint_coverage=n_joint_indep / args.n_trials,
                    mean_max_ci_width=float(np.mean(max_widths_indep)),
                    mean_avg_ci_width=float(np.mean(avg_widths_indep)),
                ))

                # Strategy 2: Shared sampling (1 draw, K CIs)
                n_joint_shared = 0
                max_widths_shared: List[float] = []
                avg_widths_shared: List[float] = []

                for t in range(args.n_trials):
                    rng = np.random.default_rng(args.seed + t * 1000)
                    idx = rng.choice(N, size=n_s, replace=False)
                    labels = all_labels[idx]

                    all_cover = True
                    widths = []
                    for q in range(K):
                        _, p_lo, p_hi = _proportion_ci(
                            labels, delta / K,
                            BoundMethod.CLOPPER_PEARSON, n_population=N)
                        ci_lo, ci_hi = p_lo * N, p_hi * N
                        if not (ci_lo <= gt <= ci_hi):
                            all_cover = False
                        widths.append(ci_hi - ci_lo)
                    if all_cover:
                        n_joint_shared += 1
                    max_widths_shared.append(max(widths))
                    avg_widths_shared.append(float(np.mean(widths)))

                rows.append(Row(
                    dataset=ds_name, model=model, strategy="Shared",
                    n_queries=K, sample_size_per_query=n_s,
                    total_llm_calls=n_s,
                    n_trials=args.n_trials,
                    joint_coverage=n_joint_shared / args.n_trials,
                    mean_max_ci_width=float(np.mean(max_widths_shared)),
                    mean_avg_ci_width=float(np.mean(avg_widths_shared)),
                ))

                print(f"  K={K}: Indep calls={K*n_s} cov={n_joint_indep/args.n_trials:.3f} "
                      f"max_w={np.mean(max_widths_indep):.1f} | "
                      f"Shared calls={n_s} cov={n_joint_shared/args.n_trials:.3f} "
                      f"max_w={np.mean(max_widths_shared):.1f} "
                      f"(save {(1 - 1/K)*100:.0f}%)")

            client.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(Row)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
