"""E7 — SEM_GROUPBY simultaneous coverage experiment (M2).

Reports, across (workload, sample_size) combinations, the empirical joint
coverage of the per-class CIs returned by :func:`vaqp_groupby`. The
target is the user-supplied ``confidence`` (default 0.95) on the *joint*
event "every class CI covers its true count".

When ``--cheap_model`` is left empty the experiment runs against the
deterministic mock LLM (free, ~5s on a 12-core box). When a real model
name is provided the experiment routes calls through OpenAI with the
shared SQLite cache, exactly as in E2 / E5.

Run from the repo root::

    python -m experiments.m2_groupby_coverage                      # mock
    python -m experiments.m2_groupby_coverage --cheap_model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.data import (
    CategoricalWorkload,
    make_sentiment_workload,
    sentiment_label_fn,
)
from vaqp.estimators import BoundMethod, vaqp_groupby
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, MockLLMClient, load_api_key


@dataclass
class GroupByRow:
    workload: str
    n_population: int
    sample_size: int
    confidence: float
    bound_method: str
    joint_coverage: float
    per_class_coverage: Dict[str, float]
    mean_ci_width: Dict[str, float]


def _build_workloads(
    population: int, seed: int
) -> Dict[str, CategoricalWorkload]:
    return {
        "skewed_4cls": make_sentiment_workload(
            n_documents=population, seed=seed
        ),
        "uniform_4cls": make_sentiment_workload(
            n_documents=population,
            target_distribution={
                "positive": 0.25,
                "negative": 0.25,
                "neutral": 0.25,
                "mixed": 0.25,
            },
            seed=seed + 1,
        ),
        "rare_class": make_sentiment_workload(
            n_documents=population,
            target_distribution={
                "positive": 0.70,
                "negative": 0.20,
                "neutral": 0.07,
                "mixed": 0.03,  # rare class stresses the Bonferroni split
            },
            seed=seed + 2,
        ),
    }


def _prime_classify_cache(
    *,
    wl: CategoricalWorkload,
    client,
    max_workers: int,
) -> None:
    """Run ``client.classify`` on every doc once to populate the cache.

    With the disk cache enabled, the trial loop afterwards is pure cache
    hits and runs in seconds. SQLite WAL plus the cache lock make the
    parallel writes safe.
    """
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(client.classify, wl.predicate, doc, list(wl.classes))
            for doc in wl.documents
        ]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"prime-classify ({wl.predicate[:24]}..)",
            leave=False,
        ):
            fut.result()


def _trial_block(
    *,
    wl: CategoricalWorkload,
    cheap,
    sample_size: int,
    n_trials: int,
    confidence: float,
    bound_method: BoundMethod,
    base_seed: int,
) -> GroupByRow:
    n_joint = 0
    per_class_hits = {c: 0 for c in wl.classes}
    width_sums = {c: 0.0 for c in wl.classes}
    for trial in tqdm(
        range(n_trials),
        desc=f"E7[{type(cheap).__name__[:8]}.. n={sample_size}]",
        leave=False,
    ):
        rng = np.random.default_rng(base_seed + trial)
        est = vaqp_groupby(
            population=wl.documents,
            predicate=wl.predicate,
            classes=wl.classes,
            llm=cheap,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=bound_method,
            rng=rng,
        )
        if est.covers(wl.true_counts):
            n_joint += 1
        for cls in wl.classes:
            low, high = est.ci[cls]
            if low <= wl.true_counts[cls] <= high:
                per_class_hits[cls] += 1
            width_sums[cls] += high - low

    return GroupByRow(
        workload="",
        n_population=len(wl),
        sample_size=sample_size,
        confidence=confidence,
        bound_method=bound_method.value,
        joint_coverage=n_joint / n_trials,
        per_class_coverage={c: per_class_hits[c] / n_trials for c in wl.classes},
        mean_ci_width={c: width_sums[c] / n_trials for c in wl.classes},
    )


def _print_table(rows: List[GroupByRow]) -> None:
    headers = ("workload", "n", "bound", "joint_cov", "min_per_class_cov", "mean_width")
    widths = (15, 6, 12, 10, 18, 12)
    print(" ".join(f"{h:<{w}}" for h, w in zip(headers, widths)))
    print("-" * (sum(widths) + len(widths)))
    for r in rows:
        min_per_cls = min(r.per_class_coverage.values())
        mean_w = np.mean(list(r.mean_ci_width.values()))
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        r.workload,
                        r.sample_size,
                        r.bound_method,
                        f"{r.joint_coverage:.3f}",
                        f"{min_per_cls:.3f}",
                        f"{mean_w:.0f}",
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[GroupByRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Flatten per-class fields into "<class>_cov" / "<class>_width" columns.
    if not rows:
        return
    classes = sorted(rows[0].per_class_coverage.keys())
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        head = [
            "workload",
            "n_population",
            "sample_size",
            "confidence",
            "bound_method",
            "joint_coverage",
        ]
        for c in classes:
            head.append(f"cov_{c}")
        for c in classes:
            head.append(f"width_{c}")
        w.writerow(head)
        for r in rows:
            row = [
                r.workload,
                r.n_population,
                r.sample_size,
                r.confidence,
                r.bound_method,
                r.joint_coverage,
            ]
            for c in classes:
                row.append(r.per_class_coverage.get(c, ""))
            for c in classes:
                row.append(r.mean_ci_width.get(c, ""))
            w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument(
        "--sample_sizes", type=int, nargs="+", default=[50, 100, 200, 500]
    )
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument(
        "--bound_method",
        choices=["hoeffding", "empirical_bernstein", "clopper_pearson"],
        default="empirical_bernstein",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--cheap_model",
        default="",
        help="If empty, uses the deterministic mock LLM (free).",
    )
    parser.add_argument("--apikey_file", default="apikey")
    parser.add_argument(
        "--cache_path",
        default=".vaqp_llm_cache/cache.sqlite3",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=16,
        help="ThreadPoolExecutor size for the cache-priming pass.",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "results" / "e7_groupby_coverage.csv"),
    )
    args = parser.parse_args()

    workloads = _build_workloads(population=args.population, seed=args.seed)
    bound = BoundMethod(args.bound_method)

    use_real = bool(args.cheap_model)
    if use_real:
        api_key = load_api_key(path=args.apikey_file)
        cheap_inner = OpenAIClient(api_key=api_key, model=args.cheap_model)
        cheap = DiskCachedLLMClient(inner=cheap_inner, cache_path=args.cache_path)
    else:
        cheap_inner = None

    rows: List[GroupByRow] = []
    t0 = time.perf_counter()
    for name, wl in workloads.items():
        if use_real:
            cheap_for_wl = cheap  # same cached client; classify keys include classes
        else:
            cheap_for_wl = MockLLMClient(
                label_fn=lambda _p, _d: False,
                classify_fn=sentiment_label_fn(wl),
            )
        print(
            f"\n>>> Workload: {name}  N={len(wl)}  classes={list(wl.classes)} "
            f"true_counts={wl.true_counts}"
        )
        if use_real:
            _prime_classify_cache(
                wl=wl, client=cheap_for_wl, max_workers=args.max_workers
            )
        for n in args.sample_sizes:
            if n > len(wl):
                continue
            row = _trial_block(
                wl=wl,
                cheap=cheap_for_wl,
                sample_size=n,
                n_trials=args.n_trials,
                confidence=args.confidence,
                bound_method=bound,
                base_seed=args.seed + 13 * len(rows),
            )
            row.workload = name
            rows.append(row)

    elapsed = time.perf_counter() - t0
    print()
    _print_table(rows)
    _write_csv(rows, Path(args.out))

    print("\n=== KPI: simultaneous coverage of class counts ===")
    target = args.confidence
    n_pass = sum(1 for r in rows if r.joint_coverage >= target - 0.05)
    print(
        f"  Target joint coverage: {target:.2f} (Bonferroni nominal); "
        f"{n_pass}/{len(rows)} configurations meet target - 0.05"
    )
    if use_real:
        print("\n=== Cost / cache ===")
        print(f"  cheap stats:  {cheap_inner.stats()}")
        print(
            f"  total LLM cost incurred this run: "
            f"${cheap_inner.total_cost_usd:.4f}"
        )
        cheap.close()
    print(f"  wall-clock elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
