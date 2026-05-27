"""RQ1.2 — SEM_GROUPBY simultaneous coverage on real datasets × multiple LLMs.

Measures empirical joint CI coverage of ``vaqp_groupby`` on:
  - D2 FEVER (3-class: SUPPORTS / REFUTES / NOT ENOUGH INFO)
  - D1 Amazon Reviews (3-class: positive / negative / neutral)

Run::

    python -m experiments.rq1_groupby_coverage
    python -m experiments.rq1_groupby_coverage --n_documents 500 --n_trials 50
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

from vaqp.data import (
    CategoricalWorkload,
    load_amazon_groupby,
    load_fever_groupby,
    load_yelp_groupby,
)
from vaqp.estimators import BoundMethod, vaqp_groupby
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, MockLLMClient, load_api_key

CHEAP_MODELS = ["gpt-4o-mini", "deepseek-chat", "qwen-plus", "glm-4-flash"]
CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class GroupByRow:
    dataset: str
    model: str
    n_population: int
    n_classes: int
    sample_size: int
    n_trials: int
    confidence: float
    gt_counts_json: str
    cheap_full_counts_json: str
    cheap_gt_agreement: float
    joint_algo_coverage: float
    joint_gt_coverage: float
    mean_ci_width_json: str


# --------------- Phase 0 ---------------

def _full_pass_classify(
    wl: CategoricalWorkload,
    client,
    desc: str,
    max_workers: int,
) -> List[str]:
    """Run ``client.classify`` on every doc, return label list."""
    classes = list(wl.classes)
    labels: List[str] = [""] * len(wl)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.classify, wl.predicate, doc, classes): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            i = futures[fut]
            labels[i] = str(fut.result().label)
    return labels


def _phase0_groupby(
    wl: CategoricalWorkload,
    client,
    model_name: str,
    max_workers: int,
) -> Tuple[Dict[str, int], float]:
    """Prime cache; return (cheap_full_counts, agreement_rate)."""
    labels = _full_pass_classify(
        wl, client, desc=f"phase0/{model_name}", max_workers=max_workers)
    counts = {c: sum(1 for l in labels if l == c) for c in wl.classes}
    agreement = sum(
        1 for l, t in zip(labels, wl.true_class_per_doc) if l == t
    ) / len(wl)
    return counts, agreement


# --------------- Phase 1 ---------------

def _coverage_trials_groupby(
    wl: CategoricalWorkload,
    client,
    cheap_counts: Dict[str, int],
    gt_counts: Dict[str, int],
    sample_size: int,
    n_trials: int,
    confidence: float,
    bound_method: BoundMethod,
    base_seed: int,
) -> Tuple[float, float, Dict[str, float]]:
    """Return (joint_algo_coverage, joint_gt_coverage, mean_ci_widths)."""
    n_algo = 0
    n_gt = 0
    class_widths = {c: [] for c in wl.classes}
    for t in range(n_trials):
        rng = np.random.default_rng(base_seed + t)
        est = vaqp_groupby(
            population=wl.documents,
            predicate=wl.predicate,
            classes=list(wl.classes),
            llm=client,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=bound_method,
            rng=rng,
        )
        # Joint algo coverage (vs cheap full counts).
        if est.covers({c: float(v) for c, v in cheap_counts.items()}):
            n_algo += 1
        # Joint gt coverage.
        if est.covers({c: float(v) for c, v in gt_counts.items()}):
            n_gt += 1
        for c, (lo, hi) in est.ci.items():
            class_widths[c].append(hi - lo)

    mean_widths = {c: float(np.mean(ws)) for c, ws in class_widths.items()}
    return n_algo / n_trials, n_gt / n_trials, mean_widths


# --------------- Main ---------------

def main() -> None:
    parser = argparse.ArgumentParser(description="RQ1.2 SEM_GROUPBY coverage")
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
        Path(__file__).parent / "results" / "r1_groupby.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)
    bm = BoundMethod[args.bound_method]

    datasets: Dict[str, CategoricalWorkload] = {
        "FEVER": load_fever_groupby(n_documents=args.n_documents, split="valid", seed=args.seed),
        "Amazon": load_amazon_groupby(n_documents=args.n_documents, seed=args.seed),
        "Yelp": load_yelp_groupby(n_documents=args.n_documents, seed=args.seed),
    }

    rows: List[GroupByRow] = []
    t0 = time.perf_counter()

    for ds_name, wl in datasets.items():
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={len(wl)}  classes={wl.classes}")
        print(f"  gt_counts={wl.true_counts}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            print(f"\n  [{model}] Phase 0 ...")
            cheap_counts, agreement = _phase0_groupby(
                wl, client, model, args.max_workers)
            print(f"    cheap_counts={cheap_counts}  agreement={agreement:.3f}")

            for n_s in args.sample_sizes:
                if n_s > len(wl):
                    continue
                algo_cov, gt_cov, mean_w = _coverage_trials_groupby(
                    wl, client, cheap_counts, wl.true_counts,
                    n_s, args.n_trials, args.confidence, bm,
                    base_seed=args.seed + hash((ds_name, model, n_s)) % 10000,
                )
                row = GroupByRow(
                    dataset=ds_name, model=model,
                    n_population=len(wl), n_classes=len(wl.classes),
                    sample_size=n_s, n_trials=args.n_trials,
                    confidence=args.confidence,
                    gt_counts_json=json.dumps(wl.true_counts),
                    cheap_full_counts_json=json.dumps(cheap_counts),
                    cheap_gt_agreement=agreement,
                    joint_algo_coverage=algo_cov,
                    joint_gt_coverage=gt_cov,
                    mean_ci_width_json=json.dumps(
                        {c: round(v, 1) for c, v in mean_w.items()}),
                )
                rows.append(row)
                tag = "✓" if algo_cov >= args.confidence - 0.03 else "✗"
                print(f"    n={n_s:>4}  algo_cov={algo_cov:.3f}{tag}  "
                      f"gt_cov={gt_cov:.3f}")
            client.close()

    elapsed = time.perf_counter() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(GroupByRow)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")

    n_pass = sum(1 for r in rows if r.joint_algo_coverage >= args.confidence - 0.03)
    print(f"\n=== RQ1.2 Summary ===")
    print(f"  Configurations: {len(rows)}")
    print(f"  Joint algo coverage ≥ {args.confidence - 0.03:.2f}: {n_pass}/{len(rows)}")
    print(f"  Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
