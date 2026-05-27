"""RQ2.1 — FILTER: VAQP vs Naive / SUPG / ABae / LOTUS.

For each (dataset, model, sample_size) we run N trials of each method
and report coverage + CI width. All methods share the same disk-cached
LLM so cost is zero after the Phase-0 cache priming done in RQ1.

Run::

    python -m experiments.rq2_filter_comparison
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.data import load_fever_filter, load_amazon_filter, load_yelp_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.baselines.naive import naive_count
from vaqp.baselines.supg import supg_count
from vaqp.baselines.abae import abae_count
from vaqp.baselines.lotus import lotus_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CHEAP_MODELS = ["gpt-4o-mini", "deepseek-chat", "qwen-plus"]
CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class Row:
    dataset: str
    model: str
    method: str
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


def _full_pass_filter(wl, client, desc, max_workers):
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


def _run_trials_filter(
    wl: LabeledFilterWorkload,
    client: DiskCachedLLMClient,
    method: str,
    cheap_full_count: int,
    gt_count: int,
    sample_size: int,
    n_trials: int,
    confidence: float,
    base_seed: int,
    proxy_scores: Optional[List[float]] = None,
) -> Row:
    n_algo = 0
    n_gt = 0
    widths: List[float] = []

    for t in range(n_trials):
        rng = np.random.default_rng(base_seed + t)

        if method == "VAQP":
            est = vaqp_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence,
                bound_method=BoundMethod.EMPIRICAL_BERNSTEIN, rng=rng)
        elif method == "VAQP-CP":
            est = vaqp_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence,
                bound_method=BoundMethod.CLOPPER_PEARSON, rng=rng)
        elif method == "Naive":
            est = naive_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence, rng=rng)
        elif method == "SUPG":
            est = supg_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, proxy_scores=proxy_scores, sample_size=sample_size,
                confidence=confidence, rng=rng)
        elif method == "ABae":
            est = abae_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence, rng=rng)
        elif method == "LOTUS":
            est = lotus_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence, rng=rng)
        else:
            raise ValueError(f"Unknown method: {method}")

        if est.covers(cheap_full_count):
            n_algo += 1
        if est.covers(gt_count):
            n_gt += 1
        widths.append(est.ci_width)

    return Row(
        dataset=wl.name, model="", method=method,
        n_population=len(wl), sample_size=sample_size,
        n_trials=n_trials, confidence=confidence,
        gt_count=gt_count, cheap_full_count=cheap_full_count,
        algo_coverage=n_algo / n_trials,
        gt_coverage=n_gt / n_trials,
        mean_ci_width=float(np.mean(widths)),
        median_ci_width=float(np.median(widths)),
    )


METHODS = ["VAQP", "VAQP-CP", "Naive", "SUPG", "ABae", "LOTUS"]


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ2.1 FILTER comparison")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=CHEAP_MODELS)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "r2_filter.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)

    datasets: Dict[str, LabeledFilterWorkload] = {
        "FEVER": load_fever_filter(n_documents=args.n_documents, split="valid", seed=args.seed),
        "Amazon": load_amazon_filter(n_documents=args.n_documents, seed=args.seed),
        "Yelp": load_yelp_filter(n_documents=args.n_documents, seed=args.seed),
    }

    rows: List[Row] = []
    t0 = time.perf_counter()

    for ds_name, wl in datasets.items():
        gt_count = wl.true_count
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={len(wl)}  gt_count={gt_count}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            # Prime cache + get cheap full count + proxy scores for SUPG.
            print(f"\n  [{model}] Phase 0 ...")
            cheap_labels = _full_pass_filter(
                wl, client, f"phase0/{model}", args.max_workers)
            cheap_count = int(cheap_labels.sum())
            proxy_scores = [float(l) for l in cheap_labels]
            print(f"    cheap_count={cheap_count}")

            for n_s in args.sample_sizes:
                if n_s > len(wl):
                    continue
                print(f"\n    n={n_s}")
                for method in METHODS:
                    row = _run_trials_filter(
                        wl, client, method, cheap_count, gt_count,
                        n_s, args.n_trials, args.confidence,
                        base_seed=args.seed + hash((ds_name, model, n_s, method)) % 10000,
                        proxy_scores=proxy_scores,
                    )
                    row.model = model
                    row.dataset = ds_name
                    rows.append(row)
                    tag = "✓" if row.algo_coverage >= args.confidence - 0.03 else "✗"
                    print(f"      {method:<8} algo={row.algo_coverage:.3f}{tag}  "
                          f"gt={row.gt_coverage:.3f}  "
                          f"width={row.mean_ci_width:.1f}")
            client.close()

    elapsed = time.perf_counter() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(Row)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")

    # Summary.
    for method in METHODS:
        mr = [r for r in rows if r.method == method]
        avg_cov = np.mean([r.algo_coverage for r in mr])
        avg_w = np.mean([r.mean_ci_width for r in mr])
        print(f"  {method:<8} avg_algo_cov={avg_cov:.3f}  avg_width={avg_w:.1f}")
    print(f"Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
