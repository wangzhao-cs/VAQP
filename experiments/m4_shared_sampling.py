"""E9 — Multi-predicate shared sampling (M4).

Compares two ways of answering ``count(P_i)`` for ``m`` predicates on the
same population:

1. **Independent.** For each predicate ``P_i``, draw an independent
   uniform sample of size ``n`` and run :func:`vaqp_count`. The total
   sample budget is ``m * n`` (each predicate sees a fresh sample). The
   joint confidence is Bonferroni-corrected to ``1 - alpha/m``.
2. **Shared.** Draw a single sample of size ``n`` and run
   :func:`vaqp_count_multi`. Every predicate is evaluated on the *same*
   ``n`` documents. Joint confidence is the same Bonferroni level.

We measure for each strategy:

* per-predicate CI coverage of the true count,
* joint coverage of all ``m`` true counts simultaneously,
* mean CI width per predicate,
* total LLM calls used (``m * n`` for both — sharing does not save
  per-pair calls, but it unlocks the joint-conjunction CI for free).

Additionally, *shared* sampling can compute an **AND-of-all** conjunction
CI that the independent strategy cannot produce. We empirically validate
that this conjunction CI also meets its nominal level. This is the M4
contribution.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from vaqp.data import keyword_predicate_label_fn
from vaqp.estimators import BoundMethod, vaqp_count, vaqp_count_multi
from vaqp.llm import MockLLMClient


@dataclass
class SharedRow:
    workload: str
    n_predicates: int
    n_population: int
    sample_size: int
    confidence: float
    indep_joint_coverage: float
    shared_joint_coverage: float
    indep_per_pred_coverage: Dict[str, float] = field(default_factory=dict)
    shared_per_pred_coverage: Dict[str, float] = field(default_factory=dict)
    indep_mean_widths: Dict[str, float] = field(default_factory=dict)
    shared_mean_widths: Dict[str, float] = field(default_factory=dict)
    shared_conjunction_coverage: float = 0.0
    shared_mean_conjunction_width: float = 0.0
    indep_total_llm_calls: int = 0
    shared_total_llm_calls: int = 0


def _build_workloads(seed: int) -> Dict[str, dict]:
    """Three multi-predicate workloads with varying conjunction selectivity."""

    def make(seed: int, p_per: List[float], names: List[str], keywords: List[str]):
        rng = np.random.default_rng(seed)
        n = 1000
        flags = np.zeros((len(names), n), dtype=bool)
        for j, p in enumerate(p_per):
            flags[j] = rng.random(n) < p
        docs = []
        for i in range(n):
            tokens = []
            for j in range(len(names)):
                if flags[j, i]:
                    tokens.append(keywords[j])
                else:
                    tokens.append("(none)")
            docs.append("doc " + " | ".join(tokens) + f" id={i}")
        predicates = {names[j]: keywords[j] for j in range(len(names))}
        label_fns = {
            keywords[j]: keyword_predicate_label_fn((keywords[j],))
            for j in range(len(names))
        }
        true_counts = {names[j]: int(flags[j].sum()) for j in range(len(names))}
        true_conjunction = int(np.all(flags, axis=0).sum())
        return {
            "documents": docs,
            "predicates": predicates,
            "label_fns": label_fns,
            "true_counts": true_counts,
            "true_conjunction": true_conjunction,
        }

    # Keywords are chosen so no string is a substring of another, otherwise
    # the keyword predicate would over-fire (e.g. "eta" ⊂ "zeta") and the
    # ``true_counts`` derived from boolean flags would disagree with the
    # LLM's evaluation of the predicate.
    return {
        "m=3_balanced": make(
            seed,
            p_per=[0.30, 0.40, 0.50],
            names=["P1", "P2", "P3"],
            keywords=["alpha", "beta", "gamma"],
        ),
        "m=4_skewed": make(
            seed + 1,
            p_per=[0.50, 0.30, 0.20, 0.10],
            names=["Q1", "Q2", "Q3", "Q4"],
            keywords=["sigma", "omega", "phi", "rho"],
        ),
        "m=5_independent": make(
            seed + 2,
            p_per=[0.20, 0.20, 0.20, 0.20, 0.20],
            names=["R1", "R2", "R3", "R4", "R5"],
            keywords=["nu", "xi", "chi", "psi", "tau"],
        ),
    }


def _build_llm(label_fns: Dict[str, callable]) -> MockLLMClient:
    """One client routes by predicate string."""
    return MockLLMClient(label_fn=lambda p, d: bool(label_fns[p]("", d)))


def _trial_block(
    *,
    workload_name: str,
    wl: dict,
    sample_size: int,
    n_trials: int,
    confidence: float,
    bound_method: BoundMethod,
    base_seed: int,
) -> SharedRow:
    docs = wl["documents"]
    predicates = wl["predicates"]
    label_fns = wl["label_fns"]
    true_counts = wl["true_counts"]
    true_conjunction = wl["true_conjunction"]
    m = len(predicates)
    alpha = 1.0 - confidence
    per_pred_conf = 1.0 - alpha / m

    indep_joint_hits = 0
    shared_joint_hits = 0
    indep_per_hits = {n: 0 for n in predicates}
    shared_per_hits = {n: 0 for n in predicates}
    indep_widths = {n: 0.0 for n in predicates}
    shared_widths = {n: 0.0 for n in predicates}
    shared_conj_hits = 0
    shared_conj_widths = 0.0

    indep_total_calls = 0
    shared_total_calls = 0

    for trial in tqdm(
        range(n_trials),
        desc=f"E9[{workload_name} n={sample_size}]",
        leave=False,
    ):
        # ---- independent strategy: m fresh samples, m * n calls ----
        rng_indep = np.random.default_rng(base_seed + trial)
        per_pred_results = {}
        all_covered = True
        for name, predicate in predicates.items():
            llm = _build_llm(label_fns)
            est = vaqp_count(
                population=docs,
                predicate=predicate,
                llm=llm,
                sample_size=sample_size,
                confidence=per_pred_conf,
                bound_method=bound_method,
                rng=rng_indep,
            )
            per_pred_results[name] = est
            if est.covers(true_counts[name]):
                indep_per_hits[name] += 1
            else:
                all_covered = False
            indep_widths[name] += est.ci_width
            indep_total_calls += est.n_samples
        if all_covered:
            indep_joint_hits += 1

        # ---- shared strategy: 1 sample, m * n calls but joint inference ----
        rng_shared = np.random.default_rng(base_seed + trial + 10_000_000)
        llm_shared = _build_llm(label_fns)
        est_multi = vaqp_count_multi(
            population=docs,
            predicates=predicates,
            llm=llm_shared,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=bound_method,
            rng=rng_shared,
        )
        if est_multi.covers(true_counts):
            shared_joint_hits += 1
        for name in predicates:
            sub = est_multi.per_predicate[name]
            if sub.covers(true_counts[name]):
                shared_per_hits[name] += 1
            shared_widths[name] += sub.ci_width
        # Conjunction CI is unique to shared sampling.
        c_low, c_high = est_multi.conjunction_ci
        if c_low <= true_conjunction <= c_high:
            shared_conj_hits += 1
        shared_conj_widths += c_high - c_low
        shared_total_calls += m * sample_size

    return SharedRow(
        workload=workload_name,
        n_predicates=m,
        n_population=len(docs),
        sample_size=sample_size,
        confidence=confidence,
        indep_joint_coverage=indep_joint_hits / n_trials,
        shared_joint_coverage=shared_joint_hits / n_trials,
        indep_per_pred_coverage={n: indep_per_hits[n] / n_trials for n in predicates},
        shared_per_pred_coverage={n: shared_per_hits[n] / n_trials for n in predicates},
        indep_mean_widths={n: indep_widths[n] / n_trials for n in predicates},
        shared_mean_widths={n: shared_widths[n] / n_trials for n in predicates},
        shared_conjunction_coverage=shared_conj_hits / n_trials,
        shared_mean_conjunction_width=shared_conj_widths / n_trials,
        indep_total_llm_calls=indep_total_calls // n_trials,
        shared_total_llm_calls=shared_total_calls // n_trials,
    )


def _print_table(rows: List[SharedRow]) -> None:
    headers = (
        "workload", "m", "n",
        "indep_joint", "shared_joint",
        "shared_conj", "indep_calls", "shared_calls",
    )
    widths = (16, 4, 6, 12, 13, 12, 12, 13)
    print(" ".join(f"{h:<{w}}" for h, w in zip(headers, widths)))
    print("-" * (sum(widths) + len(widths)))
    for r in rows:
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        r.workload,
                        r.n_predicates,
                        r.sample_size,
                        f"{r.indep_joint_coverage:.3f}",
                        f"{r.shared_joint_coverage:.3f}",
                        f"{r.shared_conjunction_coverage:.3f}",
                        r.indep_total_llm_calls,
                        r.shared_total_llm_calls,
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[SharedRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "workload",
                "n_predicates",
                "n_population",
                "sample_size",
                "confidence",
                "indep_joint_coverage",
                "shared_joint_coverage",
                "indep_per_pred_coverage_min",
                "shared_per_pred_coverage_min",
                "indep_mean_width_avg",
                "shared_mean_width_avg",
                "shared_conjunction_coverage",
                "shared_mean_conjunction_width",
                "indep_total_llm_calls",
                "shared_total_llm_calls",
            )
        )
        for r in rows:
            w.writerow(
                (
                    r.workload,
                    r.n_predicates,
                    r.n_population,
                    r.sample_size,
                    r.confidence,
                    r.indep_joint_coverage,
                    r.shared_joint_coverage,
                    min(r.indep_per_pred_coverage.values()) if r.indep_per_pred_coverage else "",
                    min(r.shared_per_pred_coverage.values()) if r.shared_per_pred_coverage else "",
                    np.mean(list(r.indep_mean_widths.values())) if r.indep_mean_widths else "",
                    np.mean(list(r.shared_mean_widths.values())) if r.shared_mean_widths else "",
                    r.shared_conjunction_coverage,
                    r.shared_mean_conjunction_width,
                    r.indep_total_llm_calls,
                    r.shared_total_llm_calls,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample_sizes", type=int, nargs="+", default=[100, 200, 500]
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
        "--out",
        default=str(Path(__file__).parent / "results" / "e9_shared_sampling.csv"),
    )
    args = parser.parse_args()

    workloads = _build_workloads(seed=args.seed)
    bound = BoundMethod(args.bound_method)

    rows: List[SharedRow] = []
    t0 = time.perf_counter()
    for name, wl in workloads.items():
        print(
            f"\n>>> Workload: {name}  N={len(wl['documents'])}  "
            f"m={len(wl['predicates'])}  truths={wl['true_counts']}  "
            f"conjunction={wl['true_conjunction']}"
        )
        for n in args.sample_sizes:
            row = _trial_block(
                workload_name=name,
                wl=wl,
                sample_size=n,
                n_trials=args.n_trials,
                confidence=args.confidence,
                bound_method=bound,
                base_seed=args.seed + 23 * len(rows),
            )
            rows.append(row)

    elapsed = time.perf_counter() - t0
    print()
    _print_table(rows)
    _write_csv(rows, Path(args.out))

    print("\n=== KPI: shared sampling delivers the same coverage at the same cost ===")
    target = args.confidence
    indep_pass = sum(1 for r in rows if r.indep_joint_coverage >= target - 0.05)
    shared_pass = sum(1 for r in rows if r.shared_joint_coverage >= target - 0.05)
    conj_pass = sum(1 for r in rows if r.shared_conjunction_coverage >= target - 0.05)
    print(
        f"  Joint coverage of m predicates (independent): "
        f"{indep_pass}/{len(rows)} configurations >= {target - 0.05:.2f}"
    )
    print(
        f"  Joint coverage of m predicates (shared):      "
        f"{shared_pass}/{len(rows)} configurations >= {target - 0.05:.2f}"
    )
    print(
        f"  Conjunction CI coverage (shared only):        "
        f"{conj_pass}/{len(rows)} configurations >= {target - 0.05:.2f}"
    )

    print(f"\n  wall-clock elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
