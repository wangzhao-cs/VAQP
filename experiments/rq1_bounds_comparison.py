"""RQ1.6 — Bound method comparison: Hoeffding vs EB vs Clopper-Pearson.

Runs the same FEVER FILTER workload with all three bound methods and
compares CI width and coverage. Shows that EB and CP are strictly
tighter than Hoeffding for skewed proportions.

Run::

    python -m experiments.rq1_bounds_comparison
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.data import load_fever_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CHEAP_MODELS = ["gpt-4o-mini", "deepseek-chat"]
BOUND_METHODS = [BoundMethod.HOEFFDING, BoundMethod.EMPIRICAL_BERNSTEIN, BoundMethod.CLOPPER_PEARSON]
CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class BoundsRow:
    dataset: str
    model: str
    bound_method: str
    n_population: int
    sample_size: int
    n_trials: int
    confidence: float
    gt_count: int
    cheap_full_count: int
    algo_coverage: float
    gt_coverage: float
    mean_ci_width: float
    median_ci_width: float


def _full_pass(wl, client, desc, max_workers):
    labels = np.zeros(len(wl), dtype=bool)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.filter, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            labels[futures[fut]] = bool(fut.result().label)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ1.6 Bound comparison")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_sizes", type=int, nargs="+",
                        default=[50, 100, 200, 500])
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=CHEAP_MODELS)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "r1_bounds.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)
    wl = load_fever_filter(n_documents=args.n_documents, split="valid", seed=args.seed)
    gt_count = wl.true_count
    print(f"FEVER  N={len(wl)}  gt_count={gt_count}  p={wl.true_proportion:.3f}")

    rows: List[BoundsRow] = []
    t0 = time.perf_counter()

    for model in args.models:
        inner = OpenAIClient(api_key=api_key, model=model)
        client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

        print(f"\n  [{model}] Phase 0 ...")
        cheap_labels = _full_pass(wl, client, f"phase0/{model}", args.max_workers)
        cheap_count = int(cheap_labels.sum())
        print(f"    cheap_count={cheap_count}")

        for bm in BOUND_METHODS:
            for n_s in args.sample_sizes:
                if n_s > len(wl):
                    continue
                n_algo = 0
                n_gt = 0
                widths: List[float] = []
                for t in range(args.n_trials):
                    rng = np.random.default_rng(args.seed + t + n_s * 1000)
                    est = vaqp_count(
                        population=wl.documents,
                        predicate=wl.predicate,
                        llm=client,
                        sample_size=n_s,
                        confidence=args.confidence,
                        bound_method=bm,
                        rng=rng,
                    )
                    if est.covers(cheap_count):
                        n_algo += 1
                    if est.covers(gt_count):
                        n_gt += 1
                    widths.append(est.ci_width)

                row = BoundsRow(
                    dataset="FEVER", model=model,
                    bound_method=bm.name,
                    n_population=len(wl), sample_size=n_s,
                    n_trials=args.n_trials, confidence=args.confidence,
                    gt_count=gt_count, cheap_full_count=cheap_count,
                    algo_coverage=n_algo / args.n_trials,
                    gt_coverage=n_gt / args.n_trials,
                    mean_ci_width=float(np.mean(widths)),
                    median_ci_width=float(np.median(widths)),
                )
                rows.append(row)
                print(f"    {bm.name:<25} n={n_s:>4}  "
                      f"algo_cov={row.algo_coverage:.3f}  "
                      f"width={row.mean_ci_width:.1f}")
        client.close()

    elapsed = time.perf_counter() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(BoundsRow)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")
    print(f"Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
