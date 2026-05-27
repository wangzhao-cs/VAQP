"""RQ2.2 — GROUPBY: VAQP vs Naive / ABae / LOTUS.

Run::

    python -m experiments.rq2_groupby_comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.data import CategoricalWorkload, load_fever_groupby, load_amazon_groupby, load_yelp_groupby
from vaqp.estimators import BoundMethod, vaqp_groupby
from vaqp.baselines.naive import naive_groupby
from vaqp.baselines.abae import abae_groupby
from vaqp.baselines.lotus import lotus_groupby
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
    n_classes: int
    sample_size: int
    n_trials: int
    confidence: float
    joint_algo_coverage: float
    joint_gt_coverage: float
    mean_total_ci_width: float


def _full_pass_classify(wl, client, desc, max_workers):
    classes = list(wl.classes)
    labels = [""] * len(wl)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.classify, wl.predicate, doc, classes): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            labels[futures[fut]] = str(fut.result().label)
    return labels


def _run_trials_groupby(
    wl: CategoricalWorkload,
    client,
    method: str,
    cheap_counts: Dict[str, int],
    gt_counts: Dict[str, int],
    sample_size: int,
    n_trials: int,
    confidence: float,
    base_seed: int,
) -> Row:
    n_algo = 0
    n_gt = 0
    total_widths: List[float] = []
    class_list = list(wl.classes)

    for t in range(n_trials):
        rng = np.random.default_rng(base_seed + t)
        kw = dict(population=wl.documents, predicate=wl.predicate,
                  classes=class_list, llm=client,
                  sample_size=sample_size, confidence=confidence, rng=rng)

        if method == "VAQP":
            est = vaqp_groupby(**kw, bound_method=BoundMethod.EMPIRICAL_BERNSTEIN)
        elif method == "VAQP-CP":
            est = vaqp_groupby(**kw, bound_method=BoundMethod.CLOPPER_PEARSON)
        elif method == "Naive":
            est = naive_groupby(**kw)
        elif method == "ABae":
            est = abae_groupby(**kw)
        elif method == "LOTUS":
            est = lotus_groupby(**kw)
        else:
            raise ValueError(method)

        if est.covers({c: float(v) for c, v in cheap_counts.items()}):
            n_algo += 1
        if est.covers({c: float(v) for c, v in gt_counts.items()}):
            n_gt += 1
        tw = sum(hi - lo for lo, hi in est.ci.values())
        total_widths.append(tw)

    return Row(
        dataset="", model="", method=method,
        n_population=len(wl), n_classes=len(class_list),
        sample_size=sample_size, n_trials=n_trials, confidence=confidence,
        joint_algo_coverage=n_algo / n_trials,
        joint_gt_coverage=n_gt / n_trials,
        mean_total_ci_width=float(np.mean(total_widths)),
    )


METHODS = ["VAQP", "VAQP-CP", "Naive", "ABae", "LOTUS"]


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ2.2 GROUPBY comparison")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=CHEAP_MODELS)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "r2_groupby.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)
    datasets: Dict[str, CategoricalWorkload] = {
        "FEVER": load_fever_groupby(n_documents=args.n_documents, split="valid", seed=args.seed),
        "Amazon": load_amazon_groupby(n_documents=args.n_documents, seed=args.seed),
        "Yelp": load_yelp_groupby(n_documents=args.n_documents, seed=args.seed),
    }

    rows: List[Row] = []
    t0 = time.perf_counter()

    for ds_name, wl in datasets.items():
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={len(wl)}  classes={wl.classes}")
        print(f"  gt_counts={wl.true_counts}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            print(f"\n  [{model}] Phase 0 ...")
            labels = _full_pass_classify(wl, client, f"phase0/{model}", args.max_workers)
            cheap_counts = {c: sum(1 for l in labels if l == c) for c in wl.classes}
            print(f"    cheap_counts={cheap_counts}")

            for n_s in args.sample_sizes:
                if n_s > len(wl):
                    continue
                print(f"\n    n={n_s}")
                for method in METHODS:
                    row = _run_trials_groupby(
                        wl, client, method, cheap_counts, wl.true_counts,
                        n_s, args.n_trials, args.confidence,
                        base_seed=args.seed + hash((ds_name, model, n_s, method)) % 10000,
                    )
                    row.model = model
                    row.dataset = ds_name
                    rows.append(row)
                    tag = "✓" if row.joint_algo_coverage >= args.confidence - 0.03 else "✗"
                    print(f"      {method:<8} algo={row.joint_algo_coverage:.3f}{tag}  "
                          f"gt={row.joint_gt_coverage:.3f}  "
                          f"width={row.mean_total_ci_width:.1f}")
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

    for method in METHODS:
        mr = [r for r in rows if r.method == method]
        avg_cov = np.mean([r.joint_algo_coverage for r in mr])
        avg_w = np.mean([r.mean_total_ci_width for r in mr])
        print(f"  {method:<8} avg_algo_cov={avg_cov:.3f}  avg_total_width={avg_w:.1f}")
    print(f"Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
