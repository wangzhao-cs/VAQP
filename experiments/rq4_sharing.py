"""R4.1 — Multi-aggregate shared sampling benefit.

Compares independent vs shared sampling for m predicates on the same
population. Shared sampling (vaqp_count_multi) provides:
  - Same per-predicate coverage at the same LLM cost
  - Free conjunction CI that independent sampling cannot produce

Outputs: r4_sharing.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from vaqp.data import keyword_predicate_label_fn
from vaqp.estimators import BoundMethod, vaqp_count, vaqp_count_multi
from vaqp.llm import MockLLMClient


@dataclass
class Row:
    workload: str
    n_predicates: int
    n_population: int
    sample_size: int
    n_trials: int
    strategy: str
    joint_coverage: float
    min_per_pred_coverage: float
    mean_ci_width: float
    conjunction_coverage: float
    conjunction_ci_width: float
    total_llm_calls: int


def _build_workloads(seed: int) -> Dict[str, dict]:
    def make(seed, p_per, names, keywords):
        rng = np.random.default_rng(seed)
        n = 10000
        flags = np.zeros((len(names), n), dtype=bool)
        for j, p in enumerate(p_per):
            flags[j] = rng.random(n) < p
        docs = []
        for i in range(n):
            tokens = []
            for j in range(len(names)):
                tokens.append(keywords[j] if flags[j, i] else "(none)")
            docs.append("doc " + " | ".join(tokens) + f" id={i}")
        predicates = {names[j]: keywords[j] for j in range(len(names))}
        label_fns = {
            keywords[j]: keyword_predicate_label_fn((keywords[j],))
            for j in range(len(names))
        }
        true_counts = {names[j]: int(flags[j].sum()) for j in range(len(names))}
        true_conjunction = int(np.all(flags, axis=0).sum())
        return {
            "documents": docs, "predicates": predicates,
            "label_fns": label_fns, "true_counts": true_counts,
            "true_conjunction": true_conjunction,
        }

    return {
        "m=3_balanced": make(seed, [0.30, 0.40, 0.50],
                             ["P1", "P2", "P3"], ["alpha", "beta", "gamma"]),
        "m=5_skewed": make(seed + 1, [0.50, 0.30, 0.20, 0.10, 0.05],
                           ["Q1", "Q2", "Q3", "Q4", "Q5"],
                           ["sigma", "omega", "phi", "rho", "kappa"]),
    }


def _build_llm(label_fns):
    return MockLLMClient(label_fn=lambda p, d: bool(label_fns[p]("", d)))


def main() -> None:
    parser = argparse.ArgumentParser(description="R4.1 shared sampling")
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "r4_sharing.csv"))
    args = parser.parse_args()

    workloads = _build_workloads(args.seed)
    sample_sizes = [100, 200, 500]
    rows: List[Row] = []

    for wl_name, wl in workloads.items():
        docs = wl["documents"]
        predicates = wl["predicates"]
        label_fns = wl["label_fns"]
        tc = wl["true_counts"]
        tc_conj = wl["true_conjunction"]
        m = len(predicates)
        alpha = 0.05
        per_conf = 1.0 - alpha / m

        for ns in sample_sizes:
            # --- Independent ---
            indep_joint = 0
            indep_per = {n: 0 for n in predicates}
            indep_widths = {n: 0.0 for n in predicates}
            for t in range(args.n_trials):
                rng = np.random.default_rng(args.seed + t)
                llm = _build_llm(label_fns)
                all_ok = True
                for name, pred in predicates.items():
                    est = vaqp_count(
                        population=docs, predicate=pred, llm=llm,
                        sample_size=ns, confidence=per_conf,
                        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN, rng=rng)
                    if est.covers(tc[name]):
                        indep_per[name] += 1
                    else:
                        all_ok = False
                    indep_widths[name] += est.ci_width
                if all_ok:
                    indep_joint += 1

            rows.append(Row(
                workload=wl_name, n_predicates=m, n_population=len(docs),
                sample_size=ns, n_trials=args.n_trials, strategy="independent",
                joint_coverage=indep_joint / args.n_trials,
                min_per_pred_coverage=min(v / args.n_trials for v in indep_per.values()),
                mean_ci_width=float(np.mean([v / args.n_trials for v in indep_widths.values()])),
                conjunction_coverage=float("nan"),
                conjunction_ci_width=float("nan"),
                total_llm_calls=m * ns))

            # --- Shared ---
            shared_joint = 0
            shared_per = {n: 0 for n in predicates}
            shared_widths = {n: 0.0 for n in predicates}
            shared_conj = 0
            shared_conj_w = 0.0
            for t in range(args.n_trials):
                rng = np.random.default_rng(args.seed + t + 10_000_000)
                llm = _build_llm(label_fns)
                est = vaqp_count_multi(
                    population=docs, predicates=predicates, llm=llm,
                    sample_size=ns, confidence=0.95,
                    bound_method=BoundMethod.EMPIRICAL_BERNSTEIN, rng=rng)
                if est.covers(tc):
                    shared_joint += 1
                for name in predicates:
                    sub = est.per_predicate[name]
                    if sub.covers(tc[name]):
                        shared_per[name] += 1
                    shared_widths[name] += sub.ci_width
                lo, hi = est.conjunction_ci
                if lo <= tc_conj <= hi:
                    shared_conj += 1
                shared_conj_w += hi - lo

            rows.append(Row(
                workload=wl_name, n_predicates=m, n_population=len(docs),
                sample_size=ns, n_trials=args.n_trials, strategy="shared",
                joint_coverage=shared_joint / args.n_trials,
                min_per_pred_coverage=min(v / args.n_trials for v in shared_per.values()),
                mean_ci_width=float(np.mean([v / args.n_trials for v in shared_widths.values()])),
                conjunction_coverage=shared_conj / args.n_trials,
                conjunction_ci_width=shared_conj_w / args.n_trials,
                total_llm_calls=m * ns))

            r_i, r_s = rows[-2], rows[-1]
            print(f"{wl_name} n={ns:>4} | indep joint={r_i.joint_coverage:.3f} "
                  f"shared joint={r_s.joint_coverage:.3f} conj={r_s.conjunction_coverage:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[f.name for f in fields(Row)])
        w.writeheader()
        for r in rows:
            w.writerow({f.name: getattr(r, f.name) for f in fields(Row)})
    print(f"\n>>> Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
