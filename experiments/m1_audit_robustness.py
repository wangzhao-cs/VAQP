"""Two audit-robustness experiments (E3 + E4) on the mock LLM.

E3 — audit vs cheap-LLM noise level
    Sweep the per-call label-flip probability of the cheap LLM and measure:

    * cheap-oracle agreement rate (the "true" reliability of cheap),
    * audit SAFE rate (what VAQP claims),
    * CI coverage of the cheap LLM's full-data count,
    * CI coverage of the *oracle* full-data count, conditional on a SAFE
      audit verdict.

    A faithful audit should produce a SAFE rate that drops sharply once
    the per-call flip probability exceeds the audit's tolerance, and the
    conditional-on-SAFE coverage should remain near nominal.

E4 — audit threshold sweep
    Fix a moderate noise level (so the audit has a non-trivial decision)
    and sweep ``min_agreement_lower``. Higher thresholds should make the
    audit stricter (lower SAFE rate, but better conditional coverage).

Both experiments use the deterministic synthetic workload so the oracle
and ground truth are known exactly. The "cheap LLM" is the
``NoisyMockLLMClient`` from ``vaqp.llm.mock``; the audit oracle is the
clean ``MockLLMClient``. Run from the repo root::

    python -m experiments.m1_audit_robustness
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from tqdm import tqdm

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import keyword_predicate_label_fn, make_review_workload
from vaqp.data.workload import SyntheticWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import CachedLLMClient, MockLLMClient, NoisyMockLLMClient


@dataclass
class AuditRow:
    experiment: str
    swept_value: float
    flip_prob: float
    audit_fraction: float
    min_agreement_lower: float
    n_trials: int
    cheap_oracle_agreement: float
    audit_safe_rate: float
    coverage_vs_cheap_full: float
    coverage_vs_oracle_full: float
    coverage_vs_oracle_when_safe: float
    n_safe_trials: int


def _measure_full_agreement(
    wl: SyntheticWorkload,
    cheap: NoisyMockLLMClient,
    oracle: MockLLMClient,
) -> tuple[int, int, float]:
    """Compute (cheap_full_count, oracle_full_count, cheap_oracle_agreement).

    Both clients are run on every document once. Because the cheap client's
    flip noise is *call-time* (i.i.d.), we use a fresh seeded RNG to make the
    full pass deterministic for this experiment.
    """
    n_pop = len(wl)
    cheap_labels = np.zeros(n_pop, dtype=bool)
    oracle_labels = np.zeros(n_pop, dtype=bool)
    for i, doc in enumerate(wl.documents):
        cheap_labels[i] = bool(cheap.filter(wl.predicate, doc).label)
        oracle_labels[i] = bool(oracle.filter(wl.predicate, doc).label)
    agreement = float((cheap_labels == oracle_labels).mean())
    return int(cheap_labels.sum()), int(oracle_labels.sum()), agreement


def _run_block(
    *,
    experiment: str,
    swept_value: float,
    workload: SyntheticWorkload,
    flip_prob: float,
    audit_fraction: float,
    min_agreement_lower: float,
    sample_size: int,
    n_trials: int,
    confidence: float,
    base_seed: int,
) -> AuditRow:
    label_fn = keyword_predicate_label_fn(workload.keywords)
    # Use a fresh, seeded noisy client per block so different sweep points
    # are independent.
    noisy_rng = np.random.default_rng(base_seed + int(swept_value * 1_000))
    cheap = NoisyMockLLMClient(label_fn=label_fn, flip_prob=flip_prob, rng=noisy_rng)
    oracle = MockLLMClient(label_fn=label_fn)

    # Full-data agreement diagnostic (one pass each, no caching needed).
    cheap_full, oracle_full, agreement = _measure_full_agreement(workload, cheap, oracle)

    audit_cfg = AuditConfig(
        audit_fraction=audit_fraction,
        min_agreement_lower=min_agreement_lower,
        audit_alpha=0.05,
    )

    n_cover_cheap = 0
    n_cover_oracle = 0
    n_safe = 0
    n_safe_and_cover_oracle = 0

    for trial in range(n_trials):
        rng = np.random.default_rng(base_seed + 100_000 + trial)
        est = vaqp_count(
            population=workload.documents,
            predicate=workload.predicate,
            llm=cheap,
            sample_size=sample_size,
            confidence=confidence,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=rng,
            oracle=oracle,
            audit_config=audit_cfg,
        )
        cov_cheap = est.covers(cheap_full)
        cov_oracle = est.covers(oracle_full)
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

    return AuditRow(
        experiment=experiment,
        swept_value=swept_value,
        flip_prob=flip_prob,
        audit_fraction=audit_fraction,
        min_agreement_lower=min_agreement_lower,
        n_trials=n_trials,
        cheap_oracle_agreement=agreement,
        audit_safe_rate=audit_safe_rate,
        coverage_vs_cheap_full=coverage_vs_cheap,
        coverage_vs_oracle_full=coverage_vs_oracle,
        coverage_vs_oracle_when_safe=coverage_vs_oracle_when_safe,
        n_safe_trials=n_safe,
    )


def _print_table(rows: List[AuditRow], title: str) -> None:
    print(f"\n=== {title} ===")
    headers = (
        "swept",
        "flip_p",
        "thresh",
        "agree",
        "safe%",
        "cov_cheap",
        "cov_oracle",
        "cov|safe",
        "n_safe",
    )
    widths = (10, 8, 9, 8, 8, 11, 11, 10, 8)
    line = " ".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        cov_cond = (
            "n/a"
            if r.coverage_vs_oracle_when_safe != r.coverage_vs_oracle_when_safe
            else f"{r.coverage_vs_oracle_when_safe:.3f}"
        )
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        f"{r.swept_value:.3f}",
                        f"{r.flip_prob:.3f}",
                        f"{r.min_agreement_lower:.3f}",
                        f"{r.cheap_oracle_agreement:.3f}",
                        f"{r.audit_safe_rate:.3f}",
                        f"{r.coverage_vs_cheap_full:.3f}",
                        f"{r.coverage_vs_oracle_full:.3f}",
                        cov_cond,
                        f"{r.n_safe_trials}",
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[AuditRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "experiment",
                "swept_value",
                "flip_prob",
                "audit_fraction",
                "min_agreement_lower",
                "n_trials",
                "cheap_oracle_agreement",
                "audit_safe_rate",
                "coverage_vs_cheap_full",
                "coverage_vs_oracle_full",
                "coverage_vs_oracle_when_safe",
                "n_safe_trials",
            )
        )
        for r in rows:
            writer.writerow(
                (
                    r.experiment,
                    r.swept_value,
                    r.flip_prob,
                    r.audit_fraction,
                    r.min_agreement_lower,
                    r.n_trials,
                    r.cheap_oracle_agreement,
                    r.audit_safe_rate,
                    r.coverage_vs_cheap_full,
                    r.coverage_vs_oracle_full,
                    r.coverage_vs_oracle_when_safe,
                    r.n_safe_trials,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=2000)
    parser.add_argument("--sample_size", type=int, default=300)
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--noise_levels",
        type=float,
        nargs="+",
        default=[0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.70, 0.80, 0.85, 0.90, 0.95],
    )
    parser.add_argument(
        "--e3_threshold",
        type=float,
        default=0.85,
        help="Audit min_agreement_lower used in E3 (noise sweep).",
    )
    parser.add_argument(
        "--e4_noise",
        type=float,
        default=0.15,
        help="Cheap-LLM flip probability used in E4 (threshold sweep).",
    )
    parser.add_argument(
        "--audit_fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--out_dir",
        default=str(Path(__file__).parent / "results"),
    )
    args = parser.parse_args()

    workload = make_review_workload(
        n_documents=args.population,
        target_proportion=0.50,  # balanced is most diagnostic
        seed=args.seed,
    )
    print(
        f"Workload: balanced_p=0.50  N={len(workload)}  "
        f"true_count={workload.true_count}"
    )

    # ---- E3 -----------------------------------------------------------
    e3_rows: List[AuditRow] = []
    for noise in tqdm(args.noise_levels, desc="E3: audit vs noise"):
        e3_rows.append(
            _run_block(
                experiment="E3_audit_vs_noise",
                swept_value=noise,
                workload=workload,
                flip_prob=noise,
                audit_fraction=args.audit_fraction,
                min_agreement_lower=args.e3_threshold,
                sample_size=args.sample_size,
                n_trials=args.n_trials,
                confidence=args.confidence,
                base_seed=args.seed,
            )
        )
    _print_table(e3_rows, "E3 — Audit SAFE rate vs cheap-LLM noise")
    _write_csv(e3_rows, Path(args.out_dir) / "e3_audit_vs_noise.csv")

    # ---- E4 -----------------------------------------------------------
    e4_rows: List[AuditRow] = []
    for thr in tqdm(args.thresholds, desc="E4: audit threshold sweep"):
        e4_rows.append(
            _run_block(
                experiment="E4_audit_threshold",
                swept_value=thr,
                workload=workload,
                flip_prob=args.e4_noise,
                audit_fraction=args.audit_fraction,
                min_agreement_lower=thr,
                sample_size=args.sample_size,
                n_trials=args.n_trials,
                confidence=args.confidence,
                base_seed=args.seed,
            )
        )
    _print_table(e4_rows, "E4 — Audit threshold sweep (flip_prob fixed)")
    _write_csv(e4_rows, Path(args.out_dir) / "e4_audit_threshold.csv")


if __name__ == "__main__":
    main()
