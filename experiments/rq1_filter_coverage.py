"""RQ1.1 — SEM_FILTER coverage on real datasets × multiple LLMs.

Measures empirical CI coverage of ``vaqp_count`` on:
  - D2 FEVER (ground truth: human-annotated verifiable/not-verifiable)
  - D1 Amazon Reviews (ground truth proxy: rating <= 2)

For each (dataset, cheap_model, sample_size) we run N trials (all
from the disk cache after Phase 0) and report:
  - algo_coverage: CI covers cheap LLM's full-data count (§C1 guarantee)
  - gt_coverage:   CI covers ground-truth count (system-level metric)
  - mean_ci_width: average CI width across trials

Phase 0 is the only phase that incurs API cost; every subsequent trial
is a zero-cost cache hit.

Run::

    python -m experiments.rq1_filter_coverage
    python -m experiments.rq1_filter_coverage --n_documents 500 --n_trials 50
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

from vaqp.data import load_amazon_filter, load_fever_filter, load_yelp_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CHEAP_MODELS = ["gpt-4o-mini", "deepseek-chat", "qwen-plus", "glm-4-flash"]
CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class FilterRow:
    dataset: str
    model: str
    n_population: int
    sample_size: int
    n_trials: int
    confidence: float
    gt_count: int
    gt_proportion: float
    cheap_full_count: int
    cheap_gt_agreement: float
    algo_coverage: float
    gt_coverage: float
    mean_ci_width: float
    relative_ci_width: float


# --------------- Phase 0: full pass to prime cache + get counts ---------------

def _full_pass_filter(
    wl: LabeledFilterWorkload,
    client: DiskCachedLLMClient,
    desc: str,
    max_workers: int,
) -> np.ndarray:
    """Run ``client.filter`` on every doc, return bool array."""
    labels = np.zeros(len(wl), dtype=bool)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.filter, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            i = futures[fut]
            labels[i] = bool(fut.result().label)
    return labels


def _phase0(
    wl: LabeledFilterWorkload,
    client: DiskCachedLLMClient,
    model_name: str,
    max_workers: int,
) -> Tuple[int, float]:
    """Prime cache and return (cheap_full_count, agreement_with_gt)."""
    labels = _full_pass_filter(
        wl, client,
        desc=f"phase0/{model_name} ({wl.name[:20]})",
        max_workers=max_workers,
    )
    cheap_count = int(labels.sum())
    gt_labels = np.array(wl.ground_truth_labels, dtype=bool)
    agreement = float(np.mean(labels == gt_labels))
    return cheap_count, agreement


# --------------- Phase 1: coverage trials (all from cache) ---------------

def _coverage_trials(
    wl: LabeledFilterWorkload,
    client: DiskCachedLLMClient,
    cheap_full_count: int,
    gt_count: int,
    sample_size: int,
    n_trials: int,
    confidence: float,
    bound_method: BoundMethod,
    base_seed: int,
) -> Tuple[float, float, float]:
    """Return (algo_coverage, gt_coverage, mean_ci_width)."""
    n_algo = 0
    n_gt = 0
    widths: List[float] = []
    for t in range(n_trials):
        rng = np.random.default_rng(base_seed + t)
        est = vaqp_count(
            population=wl.documents,
            predicate=wl.predicate,
            llm=client,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=bound_method,
            rng=rng,
        )
        if est.covers(cheap_full_count):
            n_algo += 1
        if est.covers(gt_count):
            n_gt += 1
        widths.append(est.ci_width)
    return n_algo / n_trials, n_gt / n_trials, float(np.mean(widths))


# --------------- Main ---------------

def main() -> None:
    parser = argparse.ArgumentParser(description="RQ1.1 SEM_FILTER coverage")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_sizes", type=int, nargs="+",
                        default=[50, 100, 200, 500])
    parser.add_argument("--n_trials", type=int, default=100)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--bound_method", default="EMPIRICAL_BERNSTEIN",
                        choices=["HOEFFDING", "EMPIRICAL_BERNSTEIN", "CLOPPER_PEARSON"])
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=CHEAP_MODELS)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "r1_filter.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)
    bm = BoundMethod[args.bound_method]

    # Load datasets.
    datasets: Dict[str, LabeledFilterWorkload] = {
        "FEVER": load_fever_filter(n_documents=args.n_documents, split="valid", seed=args.seed),
        "Amazon": load_amazon_filter(n_documents=args.n_documents, seed=args.seed),
        "Yelp": load_yelp_filter(n_documents=args.n_documents, seed=args.seed),
    }

    rows: List[FilterRow] = []
    t0 = time.perf_counter()

    for ds_name, wl in datasets.items():
        gt_count = wl.true_count
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={len(wl)}  gt_count={gt_count}  gt_p={wl.true_proportion:.3f}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            # Phase 0: prime cache.
            print(f"\n  [{model}] Phase 0: full pass ...")
            cheap_count, agreement = _phase0(
                wl, client, model, args.max_workers)
            print(f"    cheap_count={cheap_count}  agreement={agreement:.3f}")

            # Phase 1: coverage trials.
            for n_s in args.sample_sizes:
                if n_s > len(wl):
                    continue
                algo_cov, gt_cov, mean_w = _coverage_trials(
                    wl, client, cheap_count, gt_count, n_s,
                    args.n_trials, args.confidence, bm,
                    base_seed=args.seed + hash((ds_name, model, n_s)) % 10000,
                )
                rel_w = mean_w / gt_count if gt_count > 0 else float("nan")
                row = FilterRow(
                    dataset=ds_name, model=model,
                    n_population=len(wl), sample_size=n_s,
                    n_trials=args.n_trials, confidence=args.confidence,
                    gt_count=gt_count, gt_proportion=wl.true_proportion,
                    cheap_full_count=cheap_count,
                    cheap_gt_agreement=agreement,
                    algo_coverage=algo_cov, gt_coverage=gt_cov,
                    mean_ci_width=mean_w, relative_ci_width=rel_w,
                )
                rows.append(row)
                tag = "✓" if algo_cov >= args.confidence - 0.03 else "✗"
                print(f"    n={n_s:>4}  algo_cov={algo_cov:.3f}{tag}  "
                      f"gt_cov={gt_cov:.3f}  width={mean_w:.1f}")
            client.close()

    elapsed = time.perf_counter() - t0

    # Write CSV.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(FilterRow)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")

    # Summary.
    n_pass = sum(1 for r in rows if r.algo_coverage >= args.confidence - 0.03)
    print(f"\n=== RQ1.1 Summary ===")
    print(f"  Configurations: {len(rows)}")
    print(f"  Algo coverage ≥ {args.confidence - 0.03:.2f}: {n_pass}/{len(rows)}")
    print(f"  Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
