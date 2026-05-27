"""E6 — Bias-corrected oracle CI on the real-LLM workload.

E2 surfaced an important finding: even though VAQP's statistical CI for
the *cheap* LLM's count is correct (Theorem 1), it does **not** cover the
*oracle's* count when the cheap LLM is systematically biased and the
audit's per-call check passes. As the sample size grows the cheap CI
tightens around the wrong value and ``cov(oracle | SAFE)`` collapses.

This experiment validates the §C3 *bias-corrected oracle CI*:

    oracle_ci  =  [ci_low - N (1 - p_L),  ci_high + N (1 - p_L)]

where ``p_L`` is the audit's Clopper-Pearson lower bound on the per-call
agreement rate. Combining the two intervals via union bound gives a
nominal coverage of ``confidence - audit_alpha`` for the *oracle* count.

We re-run the E2 setup on the cached gpt-4o-mini / gpt-4o pair and the
same workloads, but report **both** uncorrected and corrected coverage
side by side. Expected outcome:

* ``cov_oracle_uncorrected_when_safe`` collapses at large n (reproduces
  Finding 3 from M1_SUMMARY.md).
* ``cov_oracle_corrected_when_safe`` stays close to the nominal
  oracle-CI confidence (1 - audit_alpha), validating the correction.

Run from the repo root::

    python -m experiments.m1_bias_corrected
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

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
class BiasCorrectedRow:
    workload: str
    n_population: int
    sample_size: int
    p_target: float
    rule_truth: int
    oracle_truth: int
    cheap_full_count: int
    cheap_oracle_agreement: float
    audit_safe_rate: float
    # Coverage of cheap_full_count by the (cheap) statistical CI.
    coverage_vs_cheap: float
    # Coverage of oracle truth using the *uncorrected* cheap CI.
    coverage_vs_oracle_uncorrected: float
    coverage_vs_oracle_uncorrected_when_safe: float
    mean_uncorrected_ci_width: float
    # Coverage of oracle truth using the bias-corrected oracle CI.
    coverage_vs_oracle_corrected: float
    coverage_vs_oracle_corrected_when_safe: float
    mean_corrected_ci_width: float
    # Sanity: the audit's own observed lower bound, averaged over trials.
    mean_audit_agreement_lower: float


def _build_workloads(population: int, seed: int) -> Dict[str, SyntheticWorkload]:
    """Reuse the E2 workload zoo so the cache is shared with previous runs."""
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


def _phase0_truth(
    wl: SyntheticWorkload, client: DiskCachedLLMClient
) -> int:
    """Run ``client`` on every document once; return the count of positives."""
    truth = 0
    for doc in wl.documents:
        if client.filter(wl.predicate, doc).label:
            truth += 1
    return truth


def _agreement(
    wl: SyntheticWorkload,
    cheap: DiskCachedLLMClient,
    oracle: DiskCachedLLMClient,
) -> float:
    n_agree = 0
    for doc in wl.documents:
        c = bool(cheap.filter(wl.predicate, doc).label)
        o = bool(oracle.filter(wl.predicate, doc).label)
        if c == o:
            n_agree += 1
    return n_agree / len(wl)


def _trial_block(
    wl: SyntheticWorkload,
    cheap: DiskCachedLLMClient,
    oracle: DiskCachedLLMClient,
    cheap_full_count: int,
    oracle_truth: int,
    sample_size: int,
    n_trials: int,
    confidence: float,
    audit_cfg: AuditConfig,
    base_seed: int,
) -> BiasCorrectedRow:
    n_cov_cheap = 0
    n_cov_oracle_unc = 0
    n_cov_oracle_corr = 0
    n_safe = 0
    n_safe_unc = 0
    n_safe_corr = 0
    uncorrected_widths: List[float] = []
    corrected_widths: List[float] = []
    audit_lowers: List[float] = []

    for trial in tqdm(
        range(n_trials),
        desc=f"E6[{wl.predicate[:20]}.. n={sample_size}]",
        leave=False,
    ):
        rng = np.random.default_rng(base_seed + trial)
        est = vaqp_count(
            population=wl.documents,
            predicate=wl.predicate,
            llm=cheap,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=rng,
            oracle=oracle,
            audit_config=audit_cfg,
        )
        # Cheap CI coverage (Theorem 1).
        if est.covers(cheap_full_count):
            n_cov_cheap += 1
        # Uncorrected cheap-CI coverage of oracle.
        if est.covers(oracle_truth):
            n_cov_oracle_unc += 1
        # Corrected oracle-CI coverage of oracle.
        if est.oracle_covers(oracle_truth):
            n_cov_oracle_corr += 1

        uncorrected_widths.append(est.ci_width)
        if est.oracle_ci_width is not None:
            corrected_widths.append(est.oracle_ci_width)

        if est.audit_report:
            audit_lowers.append(est.audit_report.agreement_lower)
            if est.audit_report.verdict is AuditVerdict.SAFE:
                n_safe += 1
                if est.covers(oracle_truth):
                    n_safe_unc += 1
                if est.oracle_covers(oracle_truth):
                    n_safe_corr += 1

    return BiasCorrectedRow(
        workload="",  # filled in by caller
        n_population=len(wl),
        sample_size=sample_size,
        p_target=wl.true_proportion,
        rule_truth=wl.true_count,
        oracle_truth=oracle_truth,
        cheap_full_count=cheap_full_count,
        cheap_oracle_agreement=0.0,  # filled in by caller
        audit_safe_rate=n_safe / n_trials,
        coverage_vs_cheap=n_cov_cheap / n_trials,
        coverage_vs_oracle_uncorrected=n_cov_oracle_unc / n_trials,
        coverage_vs_oracle_uncorrected_when_safe=(
            n_safe_unc / n_safe if n_safe > 0 else float("nan")
        ),
        mean_uncorrected_ci_width=float(np.mean(uncorrected_widths)),
        coverage_vs_oracle_corrected=n_cov_oracle_corr / n_trials,
        coverage_vs_oracle_corrected_when_safe=(
            n_safe_corr / n_safe if n_safe > 0 else float("nan")
        ),
        mean_corrected_ci_width=(
            float(np.mean(corrected_widths)) if corrected_widths else float("nan")
        ),
        mean_audit_agreement_lower=(
            float(np.mean(audit_lowers)) if audit_lowers else float("nan")
        ),
    )


def _print_table(rows: List[BiasCorrectedRow]) -> None:
    headers = (
        "workload",
        "n",
        "agree",
        "safe%",
        "cov_cheap",
        "cov_O_unc|S",
        "cov_O_corr|S",
        "w_unc",
        "w_corr",
        "ratio",
    )
    widths = (18, 6, 7, 7, 10, 12, 13, 9, 9, 7)
    line = " ".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        unc_safe = (
            "n/a"
            if r.coverage_vs_oracle_uncorrected_when_safe
            != r.coverage_vs_oracle_uncorrected_when_safe
            else f"{r.coverage_vs_oracle_uncorrected_when_safe:.3f}"
        )
        corr_safe = (
            "n/a"
            if r.coverage_vs_oracle_corrected_when_safe
            != r.coverage_vs_oracle_corrected_when_safe
            else f"{r.coverage_vs_oracle_corrected_when_safe:.3f}"
        )
        ratio = (
            r.mean_corrected_ci_width / r.mean_uncorrected_ci_width
            if r.mean_uncorrected_ci_width > 0
            else float("nan")
        )
        ratio_s = "n/a" if ratio != ratio else f"{ratio:.2f}x"
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        r.workload,
                        r.sample_size,
                        f"{r.cheap_oracle_agreement:.3f}",
                        f"{r.audit_safe_rate:.3f}",
                        f"{r.coverage_vs_cheap:.3f}",
                        unc_safe,
                        corr_safe,
                        f"{r.mean_uncorrected_ci_width:.0f}",
                        f"{r.mean_corrected_ci_width:.0f}",
                        ratio_s,
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[BiasCorrectedRow], path: Path) -> None:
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
                "audit_safe_rate",
                "coverage_vs_cheap",
                "coverage_vs_oracle_uncorrected",
                "coverage_vs_oracle_uncorrected_when_safe",
                "mean_uncorrected_ci_width",
                "coverage_vs_oracle_corrected",
                "coverage_vs_oracle_corrected_when_safe",
                "mean_corrected_ci_width",
                "mean_audit_agreement_lower",
            )
        )
        for r in rows:
            writer.writerow(
                (
                    r.workload,
                    r.n_population,
                    r.sample_size,
                    r.p_target,
                    r.rule_truth,
                    r.oracle_truth,
                    r.cheap_full_count,
                    r.cheap_oracle_agreement,
                    r.audit_safe_rate,
                    r.coverage_vs_cheap,
                    r.coverage_vs_oracle_uncorrected,
                    r.coverage_vs_oracle_uncorrected_when_safe,
                    r.mean_uncorrected_ci_width,
                    r.coverage_vs_oracle_corrected,
                    r.coverage_vs_oracle_corrected_when_safe,
                    r.mean_corrected_ci_width,
                    r.mean_audit_agreement_lower,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument(
        "--sample_sizes", type=int, nargs="+", default=[50, 100, 200, 500]
    )
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--audit_fraction", type=float, default=0.20)
    parser.add_argument("--min_agreement_lower", type=float, default=0.85)
    parser.add_argument("--audit_alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cheap_model", default="gpt-4o-mini")
    parser.add_argument("--oracle_model", default="gpt-4o")
    parser.add_argument("--apikey_file", default="apikey")
    parser.add_argument(
        "--cache_path",
        default=".vaqp_llm_cache/cache.sqlite3",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "results" / "e6_bias_corrected.csv"),
    )
    args = parser.parse_args()

    api_key = load_api_key(path=args.apikey_file)
    cheap_inner = OpenAIClient(api_key=api_key, model=args.cheap_model)
    oracle_inner = OpenAIClient(api_key=api_key, model=args.oracle_model)
    cheap = DiskCachedLLMClient(inner=cheap_inner, cache_path=args.cache_path)
    oracle = DiskCachedLLMClient(inner=oracle_inner, cache_path=args.cache_path)

    audit_cfg = AuditConfig(
        audit_fraction=args.audit_fraction,
        min_agreement_lower=args.min_agreement_lower,
        audit_alpha=args.audit_alpha,
    )

    workloads = _build_workloads(population=args.population, seed=args.seed)

    rows: List[BiasCorrectedRow] = []
    t0 = time.perf_counter()

    for name, wl in workloads.items():
        print(f"\n>>> Workload: {name}  N={len(wl)}  p_target={wl.true_proportion:.2f}")
        oracle_truth = _phase0_truth(wl, oracle)
        cheap_full_count = _phase0_truth(wl, cheap)
        agreement = _agreement(wl, cheap, oracle)
        print(
            f"    oracle truth = {oracle_truth}, cheap full = {cheap_full_count}, "
            f"agreement = {agreement:.3f}"
        )

        for n in args.sample_sizes:
            if n > len(wl):
                continue
            row = _trial_block(
                wl=wl,
                cheap=cheap,
                oracle=oracle,
                cheap_full_count=cheap_full_count,
                oracle_truth=oracle_truth,
                sample_size=n,
                n_trials=args.n_trials,
                confidence=args.confidence,
                audit_cfg=audit_cfg,
                base_seed=args.seed,
            )
            row.workload = name
            row.cheap_oracle_agreement = agreement
            rows.append(row)

    elapsed = time.perf_counter() - t0
    print()
    _print_table(rows)
    _write_csv(rows, Path(args.out))

    # Summary
    print("\n=== Cost / cache ===")
    print(f"  cheap stats:  {cheap_inner.stats()}")
    print(f"  oracle stats: {oracle_inner.stats()}")
    print(
        f"  total LLM cost incurred this run: "
        f"${cheap_inner.total_cost_usd + oracle_inner.total_cost_usd:.4f}"
    )
    print(f"  wall-clock elapsed: {elapsed:.1f}s")

    print("\n=== Headline (Finding 3 fix) ===")
    target = args.confidence - args.audit_alpha
    print(
        f"  Bias-corrected oracle CI nominal coverage: {target:.2f} "
        f"(= confidence {args.confidence:.2f} - audit_alpha {args.audit_alpha:.2f})"
    )
    bad_unc = []
    good_corr = []
    for r in rows:
        if r.audit_safe_rate < 0.05:
            continue  # too few SAFE trials to evaluate
        if r.coverage_vs_oracle_uncorrected_when_safe < target:
            bad_unc.append(
                f"{r.workload} n={r.sample_size}: "
                f"unc={r.coverage_vs_oracle_uncorrected_when_safe:.3f}"
            )
        if r.coverage_vs_oracle_corrected_when_safe >= target:
            good_corr.append(
                f"{r.workload} n={r.sample_size}: "
                f"corr={r.coverage_vs_oracle_corrected_when_safe:.3f}"
            )
    print(f"  Uncorrected CI undercovers in {len(bad_unc)} configs:")
    for s in bad_unc:
        print(f"    - {s}")
    print(f"  Corrected CI hits target in {len(good_corr)} configs:")
    for s in good_corr:
        print(f"    + {s}")

    cheap.close()
    oracle.close()


if __name__ == "__main__":
    main()
