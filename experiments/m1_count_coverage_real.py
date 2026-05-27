"""Real-LLM version of the M1 KPI experiment.

Where ``m1_count_coverage.py`` uses a deterministic mock LLM, this script
uses **gpt-4o-mini as the cheap LLM** and **gpt-4o as both the audit
oracle and the reference algorithm**. The notion of "ground truth" is
therefore the full-data execution by gpt-4o, matching the cascade
narrative used by Sema and Cortex AISQL.

Workflow
--------
1. Generate a small synthetic workload (default 1,000 documents).
2. **Phase 0 — Reference truth.** Call gpt-4o on every document once and
   cache the labels. The cached count is the "true" aggregate.
3. **Phase 1 — Coverage.** Run ``vaqp_count`` with gpt-4o-mini for many
   independent trials. Because the disk cache is shared across trials,
   each unique document is queried at most once per model. We measure
   empirical CI coverage relative to the Phase 0 truth.
4. **Phase 2 — Audit.** Run a separate batch of trials with the audit
   verifier enabled (oracle = gpt-4o). Report SAFE / UNSAFE rates.

The script reports per-workload coverage, cheap-vs-oracle agreement
rate, and a final cost summary. Total budget for the default settings is
typically well under one US dollar after the first run; subsequent runs
are essentially free thanks to the disk cache.

Run from the repo root::

    python -m experiments.m1_count_coverage_real

Useful flags::

    --population 500    # smaller / cheaper
    --n_trials 30
    --sample_size 200
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import keyword_predicate_label_fn, make_review_workload
from vaqp.data.workload import SyntheticWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import (
    DiskCachedLLMClient,
    OpenAIClient,
    load_api_key,
)


@dataclass
class WorkloadResult:
    name: str
    n_population: int
    sample_size: int
    p_target: float
    rule_truth: int
    oracle_truth: int
    cheap_full_count: int
    cheap_oracle_agreement: float
    # KPI #1: covers the cheap LLM's full-data count -- this is what
    # Theorem 1 in the VAQP paper §C1 promises (the CI is about the cheap
    # statistical functional, not about an external oracle).
    coverage_vs_cheap: float
    # Secondary metric: covers the oracle's full-data count. Only expected
    # to hit ~95% when the cheap-oracle agreement is high.
    coverage_vs_oracle: float
    mean_ci_width: float
    relative_ci_width: float
    audit_safe_rate: float
    # System-level guarantee: among trials where the audit returned SAFE,
    # how often does the CI also cover the oracle truth? This combines C1
    # (statistical) and C3 (verification) into the end-to-end claim.
    coverage_vs_oracle_when_audit_safe: float


def _build_workloads(population: int, seed: int) -> Dict[str, SyntheticWorkload]:
    """Smaller, cheaper version of the workload zoo for real-LLM runs.

    Selectivities span the same regimes as the full mock zoo
    (``vaqp.data.workload.workload_zoo``) so the real-LLM rows are
    directly comparable to the mock-LLM rows.
    """
    return {
        "rare_p=0.05": make_review_workload(
            n_documents=population, target_proportion=0.05, seed=seed
        ),
        "low_p=0.20": make_review_workload(
            n_documents=population, target_proportion=0.20, seed=seed + 1
        ),
        "balanced_p=0.50": make_review_workload(
            n_documents=population, target_proportion=0.50, seed=seed + 2
        ),
        "high_p=0.85": make_review_workload(
            n_documents=population, target_proportion=0.85, seed=seed + 3
        ),
    }


def _parallel_full_pass(
    wl: SyntheticWorkload,
    client: DiskCachedLLMClient,
    desc: str,
    max_workers: int,
) -> np.ndarray:
    """Run ``client`` on every document of ``wl`` once, in parallel.

    Returns a length-N bool array of labels (in document order). Cache
    hits return immediately; cache misses dispatch a real HTTP request.
    SQLite's WAL mode plus the cache's internal lock makes this safe.
    """
    labels = np.zeros(len(wl), dtype=bool)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.filter, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=desc,
            leave=False,
        ):
            i = futures[fut]
            labels[i] = bool(fut.result().label)
    return labels


def _phase0_reference_truth(
    wl: SyntheticWorkload,
    oracle_client: DiskCachedLLMClient,
    max_workers: int,
) -> int:
    """Run the oracle on the entire population once; return the true count."""
    labels = _parallel_full_pass(
        wl,
        oracle_client,
        desc=f"oracle/full ({wl.predicate[:24]}...)",
        max_workers=max_workers,
    )
    return int(labels.sum())


def _phase0_cheap_full(
    wl: SyntheticWorkload,
    cheap_client: DiskCachedLLMClient,
    max_workers: int,
) -> Tuple[int, float, np.ndarray]:
    """Run the cheap LLM on the entire population once.

    Returns the count, a placeholder agreement rate of ``0.0`` (the real
    figure is computed by ``_agreement_rate`` once both full passes are
    cached), and a length-N bool array of the cheap labels.
    """
    labels = _parallel_full_pass(
        wl,
        cheap_client,
        desc=f"cheap/full  ({wl.predicate[:24]}...)",
        max_workers=max_workers,
    )
    return int(labels.sum()), 0.0, labels


def _agreement_rate(
    wl: SyntheticWorkload,
    cheap_client: DiskCachedLLMClient,
    oracle_client: DiskCachedLLMClient,
) -> float:
    """Compute the per-document agreement rate between cheap and oracle.

    Both clients have already populated the disk cache during Phase 0, so
    these calls are zero-cost cache hits.
    """
    n = len(wl)
    n_agree = 0
    for doc in wl.documents:
        c = bool(cheap_client.filter(wl.predicate, doc).label)
        o = bool(oracle_client.filter(wl.predicate, doc).label)
        if c == o:
            n_agree += 1
    return n_agree / n


def _coverage_and_audit_phase(
    wl: SyntheticWorkload,
    cheap_client: DiskCachedLLMClient,
    oracle_client: DiskCachedLLMClient,
    cheap_full_count: int,
    oracle_truth: int,
    sample_size: int,
    n_trials: int,
    confidence: float,
    base_seed: int,
) -> Tuple[float, float, float, float, float, float]:
    """Run a single set of trials that produce all M1 metrics jointly.

    Each trial draws an independent sample, computes a VAQP CI, runs the
    audit, and records:

    1. Whether the CI covers ``cheap_full_count`` (KPI #1 — what §C1 proves).
    2. Whether the CI covers ``oracle_truth`` (system-level secondary metric).
    3. The CI width.
    4. The audit verdict.
    5. The CI-covers-oracle outcome conditional on a SAFE audit verdict
       (the end-to-end double guarantee).
    """
    audit_cfg = AuditConfig(audit_fraction=0.2, min_agreement_lower=0.85)

    n_cover_cheap = 0
    n_cover_oracle = 0
    n_safe = 0
    n_safe_and_cover_oracle = 0
    widths: List[float] = []

    for trial in tqdm(range(n_trials), desc=f"trials[{wl.predicate[:24]}...]", leave=False):
        rng = np.random.default_rng(base_seed + trial)
        est = vaqp_count(
            population=wl.documents,
            predicate=wl.predicate,
            llm=cheap_client,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=rng,
            oracle=oracle_client,
            audit_config=audit_cfg,
        )
        widths.append(est.ci_width)
        cov_cheap = est.covers(cheap_full_count)
        cov_oracle = est.covers(oracle_truth)
        safe = est.audit_report is not None and est.audit_report.verdict is AuditVerdict.SAFE
        if cov_cheap:
            n_cover_cheap += 1
        if cov_oracle:
            n_cover_oracle += 1
        if safe:
            n_safe += 1
            if cov_oracle:
                n_safe_and_cover_oracle += 1

    coverage_vs_cheap = n_cover_cheap / n_trials
    coverage_vs_oracle = n_cover_oracle / n_trials
    audit_safe_rate = n_safe / n_trials
    coverage_vs_oracle_when_safe = (
        n_safe_and_cover_oracle / n_safe if n_safe > 0 else float("nan")
    )
    mean_width = float(np.mean(widths))
    rel_width = mean_width / oracle_truth if oracle_truth > 0 else float("nan")

    return (
        coverage_vs_cheap,
        coverage_vs_oracle,
        mean_width,
        rel_width,
        audit_safe_rate,
        coverage_vs_oracle_when_safe,
    )


def _print_report(rows: List[WorkloadResult]) -> None:
    headers = (
        "workload",
        "N",
        "n",
        "p_t",
        "oracle_T",
        "cheap_T",
        "agree",
        "cov_cheap",
        "cov_oracle",
        "ci_width",
        "rel_w",
        "safe%",
        "cov|safe",
    )
    widths = (18, 6, 6, 6, 9, 8, 7, 10, 11, 9, 9, 7, 9)
    line = " ".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        cov_cond = (
            "n/a"
            if r.coverage_vs_oracle_when_audit_safe != r.coverage_vs_oracle_when_audit_safe  # NaN check
            else f"{r.coverage_vs_oracle_when_audit_safe:.3f}"
        )
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        r.name,
                        r.n_population,
                        r.sample_size,
                        f"{r.p_target:.2f}",
                        r.oracle_truth,
                        r.cheap_full_count,
                        f"{r.cheap_oracle_agreement:.3f}",
                        f"{r.coverage_vs_cheap:.3f}",
                        f"{r.coverage_vs_oracle:.3f}",
                        f"{r.mean_ci_width:.1f}",
                        f"{r.relative_ci_width:.4f}",
                        f"{r.audit_safe_rate:.3f}",
                        cov_cond,
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[WorkloadResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "workload",
                "n_population",
                "sample_size",
                "p_target",
                "rule_truth",
                "oracle_truth",
                "cheap_full_count",
                "cheap_oracle_agreement",
                "coverage_vs_cheap",
                "coverage_vs_oracle",
                "mean_ci_width",
                "relative_ci_width",
                "audit_safe_rate",
                "coverage_vs_oracle_when_audit_safe",
            )
        )
        for r in rows:
            writer.writerow(
                (
                    r.name,
                    r.n_population,
                    r.sample_size,
                    r.p_target,
                    r.rule_truth,
                    r.oracle_truth,
                    r.cheap_full_count,
                    r.cheap_oracle_agreement,
                    r.coverage_vs_cheap,
                    r.coverage_vs_oracle,
                    r.mean_ci_width,
                    r.relative_ci_width,
                    r.audit_safe_rate,
                    r.coverage_vs_oracle_when_audit_safe,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=300)
    parser.add_argument(
        "--sample_sizes",
        type=int,
        nargs="+",
        default=[100],
        help="One or more sample sizes; each generates a separate result row.",
    )
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--n_audit_trials", type=int, default=20)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cheap_model", default="gpt-4o-mini")
    parser.add_argument("--oracle_model", default="gpt-4o")
    parser.add_argument("--apikey_file", default="apikey")
    parser.add_argument(
        "--max_workers",
        type=int,
        default=16,
        help="ThreadPoolExecutor size for the Phase-0 full passes.",
    )
    parser.add_argument(
        "--cache_path",
        default=".vaqp_llm_cache/cache.sqlite3",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "results" / "m1_coverage_real.csv"),
    )
    args = parser.parse_args()

    api_key = load_api_key(path=args.apikey_file)
    cheap_inner = OpenAIClient(api_key=api_key, model=args.cheap_model)
    oracle_inner = OpenAIClient(api_key=api_key, model=args.oracle_model)
    cheap = DiskCachedLLMClient(inner=cheap_inner, cache_path=args.cache_path)
    oracle = DiskCachedLLMClient(inner=oracle_inner, cache_path=args.cache_path)

    workloads = _build_workloads(population=args.population, seed=args.seed)

    rows: List[WorkloadResult] = []
    t0 = time.perf_counter()

    for name, wl in workloads.items():
        print(f"\n>>> Workload: {name}  N={len(wl)}  p_target={wl.true_proportion:.2f}")

        # Phase 0a: oracle full pass (defines reference truth).
        oracle_truth = _phase0_reference_truth(wl, oracle, args.max_workers)
        # Phase 0b: cheap full pass (lets us measure agreement once).
        cheap_full_count, _, _ = _phase0_cheap_full(wl, cheap, args.max_workers)
        agreement = _agreement_rate(wl, cheap, oracle)
        print(
            f"    rule truth (keyword) = {wl.true_count}, "
            f"oracle truth = {oracle_truth}, "
            f"cheap full = {cheap_full_count}, "
            f"agreement = {agreement:.3f}"
        )

        # Phase 1+2 per sample size. Phase 0 results above are reused.
        for sample_size in args.sample_sizes:
            if sample_size > len(wl):
                print(
                    f"    skipping sample_size={sample_size} "
                    f"(> N={len(wl)})"
                )
                continue
            print(f"    -- sample_size={sample_size}")
            (
                coverage_vs_cheap,
                coverage_vs_oracle,
                mean_width,
                rel_width,
                audit_safe_rate,
                coverage_vs_oracle_when_safe,
            ) = _coverage_and_audit_phase(
                wl,
                cheap,
                oracle,
                cheap_full_count=cheap_full_count,
                oracle_truth=oracle_truth,
                sample_size=sample_size,
                n_trials=args.n_trials,
                confidence=args.confidence,
                base_seed=args.seed,
            )

            rows.append(
                WorkloadResult(
                    name=name,
                    n_population=len(wl),
                    sample_size=sample_size,
                    p_target=wl.true_proportion,
                    rule_truth=wl.true_count,
                    oracle_truth=oracle_truth,
                    cheap_full_count=cheap_full_count,
                    cheap_oracle_agreement=agreement,
                    coverage_vs_cheap=coverage_vs_cheap,
                    coverage_vs_oracle=coverage_vs_oracle,
                    mean_ci_width=mean_width,
                    relative_ci_width=rel_width,
                    audit_safe_rate=audit_safe_rate,
                    coverage_vs_oracle_when_audit_safe=coverage_vs_oracle_when_safe,
                )
            )

    elapsed = time.perf_counter() - t0

    print()
    _print_report(rows)
    _write_csv(rows, Path(args.out))

    print("\n=== Cost / cache summary ===")
    print(f"  cheap stats:  {cheap_inner.stats()}")
    print(f"  oracle stats: {oracle_inner.stats()}")
    print(
        f"  cache: cheap hits/misses = {cheap.n_hits}/{cheap.n_misses}, "
        f"oracle hits/misses = {oracle.n_hits}/{oracle.n_misses}"
    )
    print(
        f"  total LLM cost incurred this run: "
        f"${cheap_inner.total_cost_usd + oracle_inner.total_cost_usd:.4f}"
    )
    print(f"  wall-clock elapsed: {elapsed:.1f}s")

    # ----------------------------- KPIs ---------------------------------
    print("\n=== M1 KPI (real LLM) ===")

    # KPI #1: statistical CI guarantee — must hold regardless of cheap-oracle gap.
    cov_cheap_min = min(r.coverage_vs_cheap for r in rows)
    kpi1_pass = cov_cheap_min >= 0.90
    print(
        "  KPI #1 (statistical, §C1 Theorem 1): "
        f"min coverage of cheap_full_count = {cov_cheap_min:.3f}  "
        f"(target >= 0.90)  {'PASS' if kpi1_pass else 'FAIL'}"
    )

    # KPI #2: audit detects unreliable cheap LLMs.
    # When agreement is low, audit_safe_rate should also be low.
    print(
        "  KPI #2 (audit sanity, §C3): audit SAFE rate vs cheap-oracle agreement"
    )
    audit_consistent = True
    for r in rows:
        marker = ""
        # Heuristic: agreement >= 0.95 should usually pass; <= 0.85 should fail.
        if r.cheap_oracle_agreement >= 0.95 and r.audit_safe_rate < 0.5:
            marker = " (?expected SAFE)"
            audit_consistent = False
        if r.cheap_oracle_agreement <= 0.85 and r.audit_safe_rate > 0.5:
            marker = " (?expected UNSAFE)"
            audit_consistent = False
        print(
            f"    {r.name:<18}  agreement={r.cheap_oracle_agreement:.3f}  "
            f"safe_rate={r.audit_safe_rate:.3f}{marker}"
        )
    print(f"    {'PASS' if audit_consistent else 'REVIEW'}")

    # KPI #3: end-to-end (system-level) guarantee — when audit SAFE, CI should
    # also cover oracle truth. Only meaningful for workloads with >= some
    # minimum number of SAFE trials.
    print("  KPI #3 (system-level, C1 + C3): cov(oracle | audit SAFE)")
    for r in rows:
        if r.coverage_vs_oracle_when_audit_safe != r.coverage_vs_oracle_when_audit_safe:
            print(
                f"    {r.name:<18}  insufficient SAFE trials "
                f"(audit safe rate {r.audit_safe_rate:.3f})"
            )
        else:
            print(
                f"    {r.name:<18}  cov(oracle | SAFE)="
                f"{r.coverage_vs_oracle_when_audit_safe:.3f}  "
                f"({int(round(r.audit_safe_rate * args.n_trials))} SAFE trials)"
            )

    cheap.close()
    oracle.close()


if __name__ == "__main__":
    main()
