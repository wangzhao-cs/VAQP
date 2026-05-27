"""R4.2 — Adaptive budget allocation across multiple predicates.

Given a total LLM-call budget B and m predicates, compare:
  1. **Equal** allocation: each predicate gets B/m calls
  2. **Variance-proportional**: pilot phase estimates per-predicate
     variance, then allocate remaining budget proportional to sqrt(var)

Reports: max CI width across predicates, joint coverage, total budget.
Outputs: r4_adaptive.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List

import numpy as np

from vaqp.data import keyword_predicate_label_fn
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import MockLLMClient


@dataclass
class Row:
    workload: str
    n_predicates: int
    total_budget: int
    n_trials: int
    strategy: str
    joint_coverage: float
    max_ci_width: float
    mean_max_ci_width: float


def _build_workloads(seed: int) -> Dict[str, dict]:
    """Workloads with varying per-predicate selectivity (=variance)."""
    def make(seed, p_per, names, keywords, n_docs=10000):
        rng = np.random.default_rng(seed)
        flags = np.zeros((len(names), n_docs), dtype=bool)
        for j, p in enumerate(p_per):
            flags[j] = rng.random(n_docs) < p
        docs = []
        for i in range(n_docs):
            tokens = [keywords[j] if flags[j, i] else "(none)" for j in range(len(names))]
            docs.append("doc " + " | ".join(tokens) + f" id={i}")
        predicates = {names[j]: keywords[j] for j in range(len(names))}
        label_fns = {keywords[j]: keyword_predicate_label_fn((keywords[j],)) for j in range(len(names))}
        true_counts = {names[j]: int(flags[j].sum()) for j in range(len(names))}
        return {"documents": docs, "predicates": predicates,
                "label_fns": label_fns, "true_counts": true_counts}

    return {
        "heterogeneous_3": make(seed, [0.05, 0.30, 0.80],
                                ["rare", "mid", "common"],
                                ["alpha", "beta", "gamma"]),
        "heterogeneous_5": make(seed + 1, [0.02, 0.10, 0.30, 0.60, 0.90],
                                ["v_rare", "rare", "mid", "common", "v_common"],
                                ["sigma", "omega", "phi", "rho", "kappa"]),
    }


def _build_llm(label_fns):
    return MockLLMClient(label_fn=lambda p, d: bool(label_fns[p]("", d)))


def _run_equal(docs, predicates, label_fns, tc, budget, n_trials, seed):
    m = len(predicates)
    per_n = budget // m
    alpha = 0.05
    per_conf = 1.0 - alpha / m
    joint_hits = 0
    max_widths = []
    for t in range(n_trials):
        rng = np.random.default_rng(seed + t)
        llm = _build_llm(label_fns)
        all_ok = True
        trial_widths = []
        for name, pred in predicates.items():
            est = vaqp_count(
                population=docs, predicate=pred, llm=llm,
                sample_size=per_n, confidence=per_conf,
                bound_method=BoundMethod.EMPIRICAL_BERNSTEIN, rng=rng)
            if not est.covers(tc[name]):
                all_ok = False
            trial_widths.append(est.ci_width)
        if all_ok:
            joint_hits += 1
        max_widths.append(max(trial_widths))
    return joint_hits / n_trials, float(np.mean(max_widths))


def _run_adaptive(docs, predicates, label_fns, tc, budget, n_trials, seed):
    """Pilot + variance-proportional allocation.

    Total LLM calls = m * pilot_n (pilot) + sum(extra) (main).
    We enforce sum(extra) = budget - m * pilot_n so the total
    never exceeds ``budget``.
    """
    m = len(predicates)
    # Pilot gets 20% of per-predicate budget, at least 10 per predicate.
    pilot_n = max(10, budget // (m * 5))
    # Ensure pilot doesn't consume entire budget.
    if m * pilot_n >= budget:
        pilot_n = max(2, budget // (m * 2))
    alpha = 0.05
    per_conf = 1.0 - alpha / m
    joint_hits = 0
    max_widths = []

    for t in range(n_trials):
        rng = np.random.default_rng(seed + t + 5_000_000)
        llm = _build_llm(label_fns)

        # Pilot: draw pilot_n docs, evaluate all predicates
        n_pop = len(docs)
        pilot_idx = rng.choice(n_pop, size=min(pilot_n, n_pop), replace=False)
        pilot_docs = [docs[int(i)] for i in pilot_idx]

        # Estimate per-predicate variance from pilot
        variances = {}
        for name, pred in predicates.items():
            labels = np.array([1.0 if bool(llm.filter(pred, d).label) else 0.0 for d in pilot_docs])
            p_hat = labels.mean()
            variances[name] = p_hat * (1 - p_hat) + 1e-6  # Bernoulli variance

        # Remaining budget after pilot (pilot cost = m * pilot_n)
        remaining = budget - m * pilot_n
        remaining = max(m, remaining)  # at least 1 per predicate

        # Allocate remaining proportional to sqrt(variance)
        sqrt_vars = {n: np.sqrt(v) for n, v in variances.items()}
        total_sv = sum(sqrt_vars.values())
        alloc = {n: max(2, int(round(remaining * sqrt_vars[n] / total_sv)))
                 for n in predicates}
        # Clamp so sum(alloc) == remaining
        total_alloc = sum(alloc.values())
        if total_alloc > remaining:
            excess = total_alloc - remaining
            biggest = max(alloc, key=alloc.get)
            alloc[biggest] = max(2, alloc[biggest] - excess)
        elif total_alloc < remaining:
            deficit = remaining - total_alloc
            biggest = max(alloc, key=alloc.get)
            alloc[biggest] += deficit

        # Run each predicate with its allocated budget (pilot NOT reused)
        all_ok = True
        trial_widths = []
        for name, pred in predicates.items():
            ns = min(alloc[name], n_pop)
            ns = max(2, ns)
            est = vaqp_count(
                population=docs, predicate=pred, llm=llm,
                sample_size=ns, confidence=per_conf,
                bound_method=BoundMethod.EMPIRICAL_BERNSTEIN, rng=rng)
            if not est.covers(tc[name]):
                all_ok = False
            trial_widths.append(est.ci_width)
        if all_ok:
            joint_hits += 1
        max_widths.append(max(trial_widths))

    return joint_hits / n_trials, float(np.mean(max_widths))


def main() -> None:
    parser = argparse.ArgumentParser(description="R4.2 adaptive budget")
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "r4_adaptive.csv"))
    args = parser.parse_args()

    workloads = _build_workloads(args.seed)
    budgets = [300, 600, 1200]
    rows: List[Row] = []

    for wl_name, wl in workloads.items():
        docs = wl["documents"]
        predicates = wl["predicates"]
        label_fns = wl["label_fns"]
        tc = wl["true_counts"]
        m = len(predicates)

        for B in budgets:
            # Equal
            eq_cov, eq_mw = _run_equal(docs, predicates, label_fns, tc, B, args.n_trials, args.seed)
            rows.append(Row(workload=wl_name, n_predicates=m, total_budget=B,
                            n_trials=args.n_trials, strategy="equal",
                            joint_coverage=eq_cov, max_ci_width=eq_mw,
                            mean_max_ci_width=eq_mw))

            # Adaptive
            ad_cov, ad_mw = _run_adaptive(docs, predicates, label_fns, tc, B, args.n_trials, args.seed)
            rows.append(Row(workload=wl_name, n_predicates=m, total_budget=B,
                            n_trials=args.n_trials, strategy="adaptive",
                            joint_coverage=ad_cov, max_ci_width=ad_mw,
                            mean_max_ci_width=ad_mw))

            print(f"{wl_name} B={B:>5} | equal: cov={eq_cov:.3f} maxw={eq_mw:.1f} "
                  f"| adaptive: cov={ad_cov:.3f} maxw={ad_mw:.1f}")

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
