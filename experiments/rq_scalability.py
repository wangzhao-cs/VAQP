"""Scalability experiment: VAQP-CP vs Naive at increasing N.

Demonstrates that VAQP maintains coverage guarantees as population
grows from N=500 to N=5000, with CI width scaling as expected (√N).

Run::

    python -m experiments.rq_scalability
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from vaqp.data import load_amazon_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.baselines.naive import naive_count
from vaqp.baselines.abae import abae_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class Row:
    dataset: str
    model: str
    method: str
    n_population: int
    sample_size: int
    sample_ratio: float
    n_trials: int
    confidence: float
    gt_count: int
    algo_coverage: float
    gt_coverage: float
    mean_ci_width: float
    relative_width: float
    wall_seconds: float


def _full_pass(wl, client, desc, max_workers):
    labels = [False] * len(wl)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.filter, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            labels[futures[fut]] = bool(fut.result().label)
    return labels


METHODS = ["VAQP-CP", "Naive", "ABae"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Scalability experiment")
    parser.add_argument("--population_sizes", type=int, nargs="+",
                        default=[500, 1000, 2000, 5000])
    parser.add_argument("--sample_ratio", type=float, default=0.2)
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=["deepseek-chat"])
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "scalability.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)
    rows: List[Row] = []

    for N in args.population_sizes:
        wl = load_amazon_filter(n_documents=N, seed=args.seed)
        gt_count = wl.true_count
        n_s = max(20, int(N * args.sample_ratio))
        print(f"\n{'='*60}")
        print(f"N={N}  gt_count={gt_count}  sample_size={n_s}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            print(f"  [{model}] Phase 0: cache priming ...")
            t0 = time.perf_counter()
            cheap_labels = _full_pass(wl, client, f"prime/{model}", args.max_workers)
            cheap_count = sum(cheap_labels)
            prime_time = time.perf_counter() - t0
            print(f"    cheap_count={cheap_count}  prime={prime_time:.1f}s")

            for method in METHODS:
                t1 = time.perf_counter()
                n_algo = 0
                n_gt = 0
                widths = []

                for t in range(args.n_trials):
                    rng = np.random.default_rng(args.seed + t + hash((N, model, method)) % 10000)

                    if method == "VAQP-CP":
                        est = vaqp_count(
                            population=wl.documents, predicate=wl.predicate,
                            llm=client, sample_size=n_s, confidence=args.confidence,
                            bound_method=BoundMethod.CLOPPER_PEARSON, rng=rng)
                    elif method == "Naive":
                        est = naive_count(
                            population=wl.documents, predicate=wl.predicate,
                            llm=client, sample_size=n_s, confidence=args.confidence,
                            rng=rng)
                    elif method == "ABae":
                        est = abae_count(
                            population=wl.documents, predicate=wl.predicate,
                            llm=client, sample_size=n_s, confidence=args.confidence,
                            rng=rng)
                    else:
                        raise ValueError(method)

                    if est.covers(cheap_count):
                        n_algo += 1
                    if est.covers(gt_count):
                        n_gt += 1
                    widths.append(est.ci_width)

                elapsed = time.perf_counter() - t1
                mean_w = float(np.mean(widths))

                row = Row(
                    dataset="Amazon", model=model, method=method,
                    n_population=N, sample_size=n_s,
                    sample_ratio=n_s / N,
                    n_trials=args.n_trials, confidence=args.confidence,
                    gt_count=gt_count,
                    algo_coverage=n_algo / args.n_trials,
                    gt_coverage=n_gt / args.n_trials,
                    mean_ci_width=mean_w,
                    relative_width=mean_w / N,
                    wall_seconds=elapsed,
                )
                rows.append(row)
                tag = "✓" if row.algo_coverage >= 0.92 else "✗"
                print(f"    {method:<10} cov={row.algo_coverage:.3f}{tag}  "
                      f"width={mean_w:.1f}  rel={row.relative_width:.3f}  "
                      f"time={elapsed:.1f}s")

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

    # Summary
    print(f"\n{'='*60}")
    print("Scalability Summary:")
    for method in METHODS:
        print(f"\n  {method}:")
        for N in args.population_sizes:
            mr = [r for r in rows if r.method == method and r.n_population == N]
            if not mr:
                continue
            c = np.mean([r.algo_coverage for r in mr])
            w = np.mean([r.mean_ci_width for r in mr])
            rw = np.mean([r.relative_width for r in mr])
            print(f"    N={N:>5}  cov={c:.3f}  width={w:.1f}  rel_width={rw:.3f}")


if __name__ == "__main__":
    main()
