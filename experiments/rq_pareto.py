"""Pareto frontier: LLM calls vs CI width for all methods.

Sweeps sample_size and reports (cost, coverage, CI width) for each method.
This is the main figure for the paper: VAQP-CP dominates Naive at every cost.

Run::

    python -m experiments.rq_pareto --models gpt-4o-mini deepseek-chat
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional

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

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class Row:
    dataset: str
    model: str
    method: str
    n_population: int
    sample_size: int
    llm_calls: int
    n_trials: int
    confidence: float
    gt_count: int
    algo_coverage: float
    gt_coverage: float
    mean_ci_width: float
    relative_width: float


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


METHODS = ["VAQP-CP", "VAQP-EB", "Naive", "SUPG", "ABae", "LOTUS"]


def _run_one(wl, client, method, cheap_count, gt_count, proxy_scores,
             sample_size, n_trials, confidence, seed):
    n_algo = 0
    n_gt = 0
    widths = []

    for t in range(n_trials):
        rng = np.random.default_rng(seed + t)

        if method == "VAQP-CP":
            est = vaqp_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence,
                bound_method=BoundMethod.CLOPPER_PEARSON, rng=rng)
        elif method == "VAQP-EB":
            est = vaqp_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence,
                bound_method=BoundMethod.EMPIRICAL_BERNSTEIN, rng=rng)
        elif method == "Naive":
            est = naive_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence,
                rng=rng)
        elif method == "SUPG":
            est = supg_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, proxy_scores=proxy_scores,
                sample_size=sample_size, confidence=confidence, rng=rng)
        elif method == "ABae":
            est = abae_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence,
                rng=rng)
        elif method == "LOTUS":
            est = lotus_count(
                population=wl.documents, predicate=wl.predicate,
                llm=client, sample_size=sample_size, confidence=confidence,
                rng=rng)
        else:
            raise ValueError(method)

        if est.covers(cheap_count):
            n_algo += 1
        if est.covers(gt_count):
            n_gt += 1
        widths.append(est.ci_width)

    n_pop = len(wl)
    mean_w = float(np.mean(widths))
    # For SUPG, cost = N (full pass) + sample_size; for others, cost = sample_size
    if method == "SUPG":
        cost = n_pop + sample_size
    else:
        cost = sample_size

    return Row(
        dataset=wl.name, model="", method=method,
        n_population=n_pop, sample_size=sample_size,
        llm_calls=cost, n_trials=n_trials, confidence=confidence,
        gt_count=gt_count,
        algo_coverage=n_algo / n_trials,
        gt_coverage=n_gt / n_trials,
        mean_ci_width=mean_w,
        relative_width=mean_w / n_pop,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pareto frontier experiment")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_sizes", type=int, nargs="+",
                        default=[20, 50, 80, 100, 150, 200, 300, 500])
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=["gpt-4o-mini", "deepseek-chat"])
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "pareto.csv"))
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
        n_pop = len(wl)
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={n_pop}  gt_count={gt_count}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            print(f"\n  [{model}] Phase 0: cache priming ...")
            cheap_labels = _full_pass(wl, client, f"phase0/{model}", args.max_workers)
            cheap_count = int(cheap_labels.sum())
            proxy_scores = [float(l) for l in cheap_labels]
            print(f"    cheap_count={cheap_count}")

            for n_s in args.sample_sizes:
                if n_s > n_pop:
                    continue
                print(f"\n    n={n_s}")
                for method in METHODS:
                    row = _run_one(
                        wl, client, method, cheap_count, gt_count,
                        proxy_scores, n_s, args.n_trials, args.confidence,
                        seed=args.seed + hash((ds_name, model, n_s, method)) % 10000,
                    )
                    row.model = model
                    row.dataset = ds_name
                    rows.append(row)
                    tag = "✓" if row.algo_coverage >= 0.92 else "✗"
                    print(f"      {method:<10} calls={row.llm_calls:>5}  "
                          f"cov={row.algo_coverage:.3f}{tag}  "
                          f"width={row.mean_ci_width:.1f}  "
                          f"rel={row.relative_width:.3f}")

            # Add Full-LLM point: cost = N, width = 0, coverage = 1.0
            for method_label in METHODS:
                rows.append(Row(
                    dataset=ds_name, model=model, method="Full-LLM",
                    n_population=n_pop, sample_size=n_pop,
                    llm_calls=n_pop, n_trials=args.n_trials,
                    confidence=args.confidence, gt_count=gt_count,
                    algo_coverage=1.0, gt_coverage=1.0,
                    mean_ci_width=0.0, relative_width=0.0,
                ))
                break  # only add one Full-LLM point per (dataset, model)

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

    # Summary per method
    print(f"\n{'='*60}")
    print("Pareto Summary (averaged over all configs):")
    for method in METHODS + ["Full-LLM"]:
        mr = [r for r in rows if r.method == method]
        if not mr:
            continue
        avg_cov = np.mean([r.algo_coverage for r in mr])
        avg_w = np.mean([r.mean_ci_width for r in mr])
        avg_cost = np.mean([r.llm_calls for r in mr])
        print(f"  {method:<10} avg_calls={avg_cost:>6.0f}  "
              f"avg_cov={avg_cov:.3f}  avg_width={avg_w:.1f}")
    print(f"Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
