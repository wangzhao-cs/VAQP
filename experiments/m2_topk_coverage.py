"""E8 — SEM_TOPK rank-CI coverage experiment (M2).

For each (workload, sample_size, k) we run ``n_trials`` repetitions of
:func:`vaqp_topk` and report:

* ``rank_ci_coverage`` — fraction of trials whose ``rank_ci`` covers the
  *true* rank of the chosen threshold in the population (i.e. how many
  population docs have score ``>= threshold``).
* ``mean_rank_low / mean_rank_high`` — average CI bounds, useful to
  visualise how the bound tightens with ``n``.
* ``recall_at_threshold`` — fraction of true top-``k`` documents whose
  score is ``>= threshold`` (a SUPG-style recall sanity check).

Like E7, runs against a deterministic mock LLM by default; pass
``--cheap_model`` to route through OpenAI.

Run from the repo root::

    python -m experiments.m2_topk_coverage
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

from vaqp.data import (
    ScoredWorkload,
    make_scored_workload,
    true_score_fn,
)
from vaqp.estimators import vaqp_topk
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, MockLLMClient, load_api_key


@dataclass
class TopKRow:
    workload: str
    n_population: int
    sample_size: int
    k: int
    confidence: float
    # Rank-CI coverage against the *true* score (system KPI; loose under
    # LLM bias).
    rank_coverage: float
    # Rank-CI coverage against the *cheap LLM's* own full-population rank
    # (algorithm KPI; matches what §C2 actually proves). Always 1.0 in
    # mock mode where cheap == truth.
    rank_coverage_vs_cheap: float
    mean_rank_low: float
    mean_rank_high: float
    mean_threshold: float
    mean_recall_at_threshold: float


def _build_workloads(population: int, seed: int) -> Dict[str, ScoredWorkload]:
    return {
        "uniform": make_scored_workload(
            n_documents=population, distribution="uniform", seed=seed
        ),
        "right_skew": make_scored_workload(
            n_documents=population, distribution="beta_2_5", seed=seed + 1
        ),
        "left_skew": make_scored_workload(
            n_documents=population, distribution="beta_5_2", seed=seed + 2
        ),
    }


def _prime_score_cache(
    *,
    wl: ScoredWorkload,
    client,
    max_workers: int,
) -> List[float]:
    """Run ``client.score`` on every doc once to populate the cache.

    Returns the cheap LLM's full-population score vector in document
    order so the trial loop can compute the §C2-aligned rank-CI KPI.
    """
    futures_to_idx = {}
    scores = [0.0] * len(wl.documents)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, doc in enumerate(wl.documents):
            futures_to_idx[pool.submit(client.score, wl.predicate, doc)] = i
        for fut in tqdm(
            as_completed(futures_to_idx),
            total=len(futures_to_idx),
            desc=f"prime-score ({wl.predicate[:24]}..)",
            leave=False,
        ):
            i = futures_to_idx[fut]
            scores[i] = float(fut.result().label)
    return scores


def _trial_block(
    *,
    wl: ScoredWorkload,
    cheap,
    k: int,
    sample_size: int,
    n_trials: int,
    confidence: float,
    base_seed: int,
    cheap_full_scores: Optional[List[float]] = None,
) -> TopKRow:
    n_covered = 0
    n_covered_vs_cheap = 0
    rank_lows: List[int] = []
    rank_highs: List[int] = []
    thresholds: List[float] = []
    recalls: List[float] = []

    true_top = set(wl.top_k_indices(k))

    for trial in tqdm(
        range(n_trials),
        desc=f"E8[{type(cheap).__name__[:8]}.. n={sample_size}]",
        leave=False,
    ):
        rng = np.random.default_rng(base_seed + trial)
        est = vaqp_topk(
            population=wl.documents,
            predicate=wl.predicate,
            k=k,
            llm=cheap,
            sample_size=sample_size,
            confidence=confidence,
            rng=rng,
        )
        # System KPI — true rank of threshold against ground-truth scores.
        true_rank = int(sum(1 for s in wl.true_scores if s >= est.threshold))
        if est.covers(true_rank):
            n_covered += 1
        # Algorithm KPI — rank against cheap LLM's full-population scores.
        if cheap_full_scores is not None:
            cheap_rank = int(sum(1 for s in cheap_full_scores if s >= est.threshold))
            if est.covers(cheap_rank):
                n_covered_vs_cheap += 1
        else:
            # Mock mode: cheap == truth, so the two KPIs coincide.
            if est.covers(true_rank):
                n_covered_vs_cheap += 1
        rank_lows.append(est.rank_ci[0])
        rank_highs.append(est.rank_ci[1])
        thresholds.append(est.threshold)
        # Recall: of the true top-k, how many have score >= threshold?
        n_recovered = sum(1 for i in true_top if wl.true_scores[i] >= est.threshold)
        recalls.append(n_recovered / k if k > 0 else 1.0)

    return TopKRow(
        workload="",
        n_population=len(wl),
        sample_size=sample_size,
        k=k,
        confidence=confidence,
        rank_coverage=n_covered / n_trials,
        rank_coverage_vs_cheap=n_covered_vs_cheap / n_trials,
        mean_rank_low=float(np.mean(rank_lows)),
        mean_rank_high=float(np.mean(rank_highs)),
        mean_threshold=float(np.mean(thresholds)),
        mean_recall_at_threshold=float(np.mean(recalls)),
    )


def _print_table(rows: List[TopKRow]) -> None:
    headers = (
        "workload", "n", "k",
        "rank_cov", "rank_cov_cheap",
        "rank_low", "rank_high",
        "thr", "recall@thr",
    )
    widths = (12, 6, 5, 10, 16, 10, 10, 8, 10)
    print(" ".join(f"{h:<{w}}" for h, w in zip(headers, widths)))
    print("-" * (sum(widths) + len(widths)))
    for r in rows:
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        r.workload,
                        r.sample_size,
                        r.k,
                        f"{r.rank_coverage:.3f}",
                        f"{r.rank_coverage_vs_cheap:.3f}",
                        f"{r.mean_rank_low:.0f}",
                        f"{r.mean_rank_high:.0f}",
                        f"{r.mean_threshold:.3f}",
                        f"{r.mean_recall_at_threshold:.3f}",
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[TopKRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "workload",
                "n_population",
                "sample_size",
                "k",
                "confidence",
                "rank_coverage",
                "rank_coverage_vs_cheap",
                "mean_rank_low",
                "mean_rank_high",
                "mean_threshold",
                "mean_recall_at_threshold",
            )
        )
        for r in rows:
            w.writerow(
                (
                    r.workload,
                    r.n_population,
                    r.sample_size,
                    r.k,
                    r.confidence,
                    r.rank_coverage,
                    r.rank_coverage_vs_cheap,
                    r.mean_rank_low,
                    r.mean_rank_high,
                    r.mean_threshold,
                    r.mean_recall_at_threshold,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument(
        "--sample_sizes", type=int, nargs="+", default=[100, 200, 500]
    )
    parser.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cheap_model", default="")
    parser.add_argument("--apikey_file", default="apikey")
    parser.add_argument(
        "--cache_path",
        default=".vaqp_llm_cache/cache.sqlite3",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "results" / "e8_topk_coverage.csv"),
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=16,
        help="ThreadPoolExecutor size for the cache-priming pass.",
    )
    args = parser.parse_args()

    workloads = _build_workloads(population=args.population, seed=args.seed)

    use_real = bool(args.cheap_model)
    if use_real:
        api_key = load_api_key(path=args.apikey_file)
        cheap_inner = OpenAIClient(api_key=api_key, model=args.cheap_model)
        cheap = DiskCachedLLMClient(inner=cheap_inner, cache_path=args.cache_path)
    else:
        cheap_inner = None

    rows: List[TopKRow] = []
    t0 = time.perf_counter()
    for name, wl in workloads.items():
        if use_real:
            cheap_for_wl = cheap
        else:
            cheap_for_wl = MockLLMClient(
                label_fn=lambda _p, _d: False,
                score_fn=true_score_fn(wl),
            )
        print(f"\n>>> Workload: {name}  N={len(wl)}")
        cheap_full_scores: Optional[List[float]] = None
        if use_real:
            cheap_full_scores = _prime_score_cache(
                wl=wl, client=cheap_for_wl, max_workers=args.max_workers
            )
        for k in args.ks:
            for n in args.sample_sizes:
                if n > len(wl) or k > len(wl):
                    continue
                row = _trial_block(
                    wl=wl,
                    cheap=cheap_for_wl,
                    k=k,
                    sample_size=n,
                    n_trials=args.n_trials,
                    confidence=args.confidence,
                    base_seed=args.seed + 17 * len(rows),
                    cheap_full_scores=cheap_full_scores,
                )
                row.workload = name
                rows.append(row)

    elapsed = time.perf_counter() - t0
    print()
    _print_table(rows)
    _write_csv(rows, Path(args.out))

    print("\n=== KPI: rank-CI coverage ===")
    target = args.confidence
    n_pass_truth = sum(1 for r in rows if r.rank_coverage >= target - 0.03)
    n_pass_cheap = sum(
        1 for r in rows if r.rank_coverage_vs_cheap >= target - 0.03
    )
    print(
        f"  Target rank coverage: {target:.2f} (Clopper-Pearson exact)"
    )
    print(
        f"  Algorithm KPI (vs. cheap LLM full-population rank, §C2): "
        f"{n_pass_cheap}/{len(rows)} configurations meet target - 0.03"
    )
    print(
        f"  System KPI    (vs. true score, sensitive to LLM bias):  "
        f"{n_pass_truth}/{len(rows)} configurations meet target - 0.03"
    )
    if use_real:
        print("\n=== Cost / cache ===")
        print(f"  cheap stats: {cheap_inner.stats()}")
        print(f"  total LLM cost: ${cheap_inner.total_cost_usd:.4f}")
        cheap.close()
    print(f"  wall-clock elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
