"""RQ2.3 — TOPK: VAQP vs Naive / SUPG / LOTUS.

Run::

    python -m experiments.rq2_topk_comparison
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

from vaqp.data import load_amazon_topk
from vaqp.data.trec_covid import load_trec_covid_topk
from vaqp.data.workload import ScoredWorkload
from vaqp.estimators.topk import vaqp_topk
from vaqp.baselines.naive import naive_topk
from vaqp.baselines.supg import supg_topk
from vaqp.baselines.lotus import lotus_topk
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
    k: int
    sample_size: int
    n_trials: int
    confidence: float
    algo_rank_coverage: float
    gt_rank_coverage: float
    mean_ci_width: float


def _full_pass_score(wl, client, desc, max_workers):
    scores = [0.0] * len(wl)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.score, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            scores[futures[fut]] = float(fut.result().label)
    return scores


def _run_trials_topk(
    wl: ScoredWorkload,
    client,
    method: str,
    cheap_full_scores: List[float],
    k: int,
    sample_size: int,
    n_trials: int,
    confidence: float,
    base_seed: int,
) -> Row:
    n_algo = 0
    n_gt = 0
    widths: List[float] = []

    for t in range(n_trials):
        rng = np.random.default_rng(base_seed + t)
        kw = dict(population=wl.documents, predicate=wl.predicate,
                  k=k, llm=client, sample_size=sample_size,
                  confidence=confidence, rng=rng)

        if method in ("VAQP", "VAQP-CP"):
            est = vaqp_topk(**kw)
        elif method == "Naive":
            est = naive_topk(**kw)
        elif method == "SUPG":
            est = supg_topk(**kw, proxy_scores=cheap_full_scores)
        elif method == "LOTUS":
            est = lotus_topk(**kw)
        else:
            raise ValueError(method)

        # Algo coverage: rank of threshold in cheap full scores.
        cheap_rank = int(sum(1 for s in cheap_full_scores if s >= est.threshold))
        if est.covers(cheap_rank):
            n_algo += 1
        # GT coverage: rank of threshold in true scores.
        gt_rank = int(sum(1 for s in wl.true_scores if s >= est.threshold))
        if est.covers(gt_rank):
            n_gt += 1
        widths.append(est.rank_ci[1] - est.rank_ci[0])

    return Row(
        dataset="", model="", method=method,
        n_population=len(wl), k=k, sample_size=sample_size,
        n_trials=n_trials, confidence=confidence,
        algo_rank_coverage=n_algo / n_trials,
        gt_rank_coverage=n_gt / n_trials,
        mean_ci_width=float(np.mean(widths)),
    )


METHODS = ["VAQP", "VAQP-CP", "Naive", "SUPG", "LOTUS"]


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ2.3 TOPK comparison")
    parser.add_argument("--n_documents", type=int, default=500)
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=CHEAP_MODELS)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "r2_topk.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)

    # Build dataset dict: Amazon + TREC-COVID queries
    datasets: Dict[str, ScoredWorkload] = {
        "Amazon": load_amazon_topk(n_documents=args.n_documents, seed=args.seed),
    }
    # Add 3 representative TREC-COVID queries
    for qid in ["1", "5", "15"]:
        datasets[f"TREC-{qid}"] = load_trec_covid_topk(query_id=qid)

    rows: List[Row] = []
    t0 = time.perf_counter()

    for ds_name, wl in datasets.items():
        print(f"\nDataset: {ds_name} TOPK  N={len(wl)}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            print(f"\n  [{model}] Phase 0 ...")
            cheap_scores = _full_pass_score(wl, client, f"phase0/{model}", args.max_workers)
            print(f"    mean_score={np.mean(cheap_scores):.3f}")

            for k in args.ks:
                for n_s in args.sample_sizes:
                    if n_s > len(wl) or k > len(wl):
                        continue
                    print(f"\n    k={k} n={n_s}")
                    for method in METHODS:
                        row = _run_trials_topk(
                            wl, client, method, cheap_scores,
                            k, n_s, args.n_trials, args.confidence,
                            base_seed=args.seed + hash((ds_name, model, k, n_s, method)) % 10000,
                        )
                        row.model = model
                        row.dataset = ds_name
                        rows.append(row)
                        tag = "✓" if row.algo_rank_coverage >= args.confidence - 0.03 else "✗"
                        print(f"      {method:<8} algo={row.algo_rank_coverage:.3f}{tag}  "
                              f"gt={row.gt_rank_coverage:.3f}  "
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

    for method in METHODS:
        mr = [r for r in rows if r.method == method]
        avg_cov = np.mean([r.algo_rank_coverage for r in mr])
        avg_w = np.mean([r.mean_ci_width for r in mr])
        print(f"  {method:<8} avg_algo_cov={avg_cov:.3f}  avg_width={avg_w:.1f}")
    print(f"Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
