"""RQ1.3 — SEM_TOPK rank-CI coverage on real datasets × multiple LLMs.

Measures empirical rank-CI coverage of ``vaqp_topk`` on:
  - D3 TREC-COVID (relevance qrels, multiple queries)
  - D1 Amazon Reviews (helpful_vote proxy)

Run::

    python -m experiments.rq1_topk_coverage
    python -m experiments.rq1_topk_coverage --n_documents 500 --n_trials 50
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

from vaqp.data import load_amazon_topk, list_trec_covid_queries, load_trec_covid_topk
from vaqp.data.workload import ScoredWorkload
from vaqp.estimators.topk import vaqp_topk
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CHEAP_MODELS = ["gpt-4o-mini", "deepseek-chat", "qwen-plus", "glm-4-flash"]
CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class TopKRow:
    dataset: str
    model: str
    n_population: int
    k: int
    sample_size: int
    n_trials: int
    confidence: float
    algo_rank_coverage: float
    gt_rank_coverage: float
    mean_rank_low: float
    mean_rank_high: float
    mean_threshold: float
    mean_recall_at_k: float


# --------------- Phase 0 ---------------

def _full_pass_score(
    wl: ScoredWorkload,
    client,
    desc: str,
    max_workers: int,
) -> List[float]:
    """Run ``client.score`` on every doc, return score list."""
    scores = [0.0] * len(wl)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.score, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            i = futures[fut]
            scores[i] = float(fut.result().label)
    return scores


# --------------- Phase 1 ---------------

def _coverage_trials_topk(
    wl: ScoredWorkload,
    client,
    cheap_full_scores: List[float],
    k: int,
    sample_size: int,
    n_trials: int,
    confidence: float,
    base_seed: int,
) -> Tuple[float, float, float, float, float, float]:
    """Return (algo_rank_cov, gt_rank_cov, mean_lo, mean_hi, mean_tau, mean_recall)."""
    n_algo = 0
    n_gt = 0
    rank_lows: List[int] = []
    rank_highs: List[int] = []
    thresholds: List[float] = []
    recalls: List[float] = []

    true_topk_set = set(wl.top_k_indices(k))

    for t in range(n_trials):
        rng = np.random.default_rng(base_seed + t)
        est = vaqp_topk(
            population=wl.documents,
            predicate=wl.predicate,
            k=k,
            llm=client,
            sample_size=sample_size,
            confidence=confidence,
            rng=rng,
        )
        # Algo coverage: rank of threshold in cheap full-pop scores.
        cheap_rank = int(sum(1 for s in cheap_full_scores if s >= est.threshold))
        if est.covers(cheap_rank):
            n_algo += 1
        # GT coverage: rank of threshold in true scores.
        gt_rank = int(sum(1 for s in wl.true_scores if s >= est.threshold))
        if est.covers(gt_rank):
            n_gt += 1

        rank_lows.append(est.rank_ci[0])
        rank_highs.append(est.rank_ci[1])
        thresholds.append(est.threshold)
        # Recall: how many true top-k have score >= threshold.
        n_recovered = sum(1 for i in true_topk_set
                          if wl.true_scores[i] >= est.threshold)
        recalls.append(n_recovered / k if k > 0 else 1.0)

    return (
        n_algo / n_trials,
        n_gt / n_trials,
        float(np.mean(rank_lows)),
        float(np.mean(rank_highs)),
        float(np.mean(thresholds)),
        float(np.mean(recalls)),
    )


# --------------- Main ---------------

def main() -> None:
    parser = argparse.ArgumentParser(description="RQ1.3 SEM_TOPK coverage")
    parser.add_argument("--n_documents", type=int, default=500,
                        help="Amazon subset size; TREC-COVID uses full query pool.")
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--sample_sizes", type=int, nargs="+",
                        default=[50, 100, 200])
    parser.add_argument("--n_trials", type=int, default=100)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_trec_queries", type=int, default=5,
                        help="Number of TREC-COVID queries to use.")
    parser.add_argument("--models", nargs="+", default=CHEAP_MODELS)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "r1_topk.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)

    # Build workload dict.
    datasets: Dict[str, ScoredWorkload] = {}

    # Amazon TOPK.
    datasets["Amazon"] = load_amazon_topk(
        n_documents=args.n_documents, seed=args.seed)

    # TREC-COVID: pick first N queries with enough judged docs.
    all_qinfos = list_trec_covid_queries()
    selected = 0
    for qid, _qtext, _n_judged, _n_rel in all_qinfos:
        if selected >= args.n_trec_queries:
            break
        try:
            twl = load_trec_covid_topk(query_id=qid)
            if len(twl) >= 100:
                datasets[f"TREC-COVID-q{qid}"] = twl
                selected += 1
        except Exception:
            continue

    rows: List[TopKRow] = []
    t0 = time.perf_counter()

    for ds_name, wl in datasets.items():
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={len(wl)}")

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            print(f"\n  [{model}] Phase 0: scoring {len(wl)} docs ...")
            cheap_scores = _full_pass_score(
                wl, client,
                desc=f"phase0/{model} ({ds_name[:16]})",
                max_workers=args.max_workers,
            )
            print(f"    done  mean_score={np.mean(cheap_scores):.3f}")

            for k in args.ks:
                for n_s in args.sample_sizes:
                    if n_s > len(wl) or k > len(wl):
                        continue
                    (algo_cov, gt_cov, m_lo, m_hi,
                     m_tau, m_recall) = _coverage_trials_topk(
                        wl, client, cheap_scores, k, n_s,
                        args.n_trials, args.confidence,
                        base_seed=args.seed + hash((ds_name, model, k, n_s)) % 10000,
                    )
                    row = TopKRow(
                        dataset=ds_name, model=model,
                        n_population=len(wl), k=k,
                        sample_size=n_s, n_trials=args.n_trials,
                        confidence=args.confidence,
                        algo_rank_coverage=algo_cov,
                        gt_rank_coverage=gt_cov,
                        mean_rank_low=m_lo, mean_rank_high=m_hi,
                        mean_threshold=m_tau,
                        mean_recall_at_k=m_recall,
                    )
                    rows.append(row)
                    tag = "✓" if algo_cov >= args.confidence - 0.03 else "✗"
                    print(f"    k={k:>3} n={n_s:>4}  "
                          f"algo_cov={algo_cov:.3f}{tag}  "
                          f"gt_cov={gt_cov:.3f}  "
                          f"recall={m_recall:.3f}")
            client.close()

    elapsed = time.perf_counter() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(TopKRow)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")

    n_pass = sum(1 for r in rows if r.algo_rank_coverage >= args.confidence - 0.03)
    print(f"\n=== RQ1.3 Summary ===")
    print(f"  Configurations: {len(rows)}")
    print(f"  Algo rank coverage ≥ {args.confidence - 0.03:.2f}: {n_pass}/{len(rows)}")
    print(f"  Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
