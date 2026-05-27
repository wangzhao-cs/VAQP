"""RQ3 — Ablation studies (R3.1–R3.4).

R3.1: Bound method ablation (Hoeffding/EB/CP) on FILTER + GROUPBY
R3.2: Audit fraction ablation → oracle CI width + coverage
R3.3: Sample ratio (n/N) sweep
R3.4: Number of classes K for GROUPBY Bonferroni

All experiments use the FEVER dataset with gpt-4o-mini (cached).

Run::

    python -m experiments.rq3_ablation
    python -m experiments.rq3_ablation --only r3.1
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import (
    load_fever_filter,
    load_fever_groupby,
    make_sentiment_workload,
)
from vaqp.estimators import BoundMethod, vaqp_count, vaqp_groupby
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, MockLLMClient, load_api_key
from vaqp.data import keyword_predicate_label_fn, sentiment_label_fn

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"
RESULTS = Path(__file__).parent / "results"


# ==================== R3.1: Bound method ablation ====================

@dataclass
class R31Row:
    operator: str
    bound_method: str
    sample_size: int
    n_trials: int
    confidence: float
    algo_coverage: float
    mean_ci_width: float


def run_r31(n_doc: int, n_trials: int, seed: int) -> List[R31Row]:
    """Bound method ablation on FILTER + GROUPBY (mock LLM, fast)."""
    print("\n=== R3.1: Bound method ablation ===")
    rows: List[R31Row] = []
    bms = [BoundMethod.HOEFFDING, BoundMethod.EMPIRICAL_BERNSTEIN, BoundMethod.CLOPPER_PEARSON]
    sample_sizes = [50, 100, 200, 500]

    # FILTER
    from vaqp.data import make_review_workload
    wl = make_review_workload(n_documents=n_doc, target_proportion=0.3, seed=seed)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    llm = MockLLMClient(label_fn=label_fn)
    truth = wl.true_count

    for bm in bms:
        for ns in sample_sizes:
            n_cov = 0
            widths = []
            for t in range(n_trials):
                est = vaqp_count(
                    population=wl.documents, predicate=wl.predicate,
                    llm=llm, sample_size=ns, confidence=0.95,
                    bound_method=bm, rng=np.random.default_rng(seed + t))
                if est.covers(truth):
                    n_cov += 1
                widths.append(est.ci_width)
            rows.append(R31Row(
                operator="FILTER", bound_method=bm.name,
                sample_size=ns, n_trials=n_trials, confidence=0.95,
                algo_coverage=n_cov / n_trials,
                mean_ci_width=float(np.mean(widths))))
            print(f"  FILTER {bm.name:<25} n={ns:>4} cov={rows[-1].algo_coverage:.3f} w={rows[-1].mean_ci_width:.1f}")

    # GROUPBY
    wl_g = make_sentiment_workload(n_documents=n_doc, seed=seed)
    llm_g = MockLLMClient(
        label_fn=lambda _p, _d: False,
        classify_fn=sentiment_label_fn(wl_g))
    gt_counts = wl_g.true_counts

    for bm in bms:
        for ns in sample_sizes:
            n_cov = 0
            widths = []
            for t in range(n_trials):
                est = vaqp_groupby(
                    population=wl_g.documents, predicate=wl_g.predicate,
                    classes=list(wl_g.classes), llm=llm_g,
                    sample_size=ns, confidence=0.95,
                    bound_method=bm, rng=np.random.default_rng(seed + t))
                if est.covers({c: float(v) for c, v in gt_counts.items()}):
                    n_cov += 1
                tw = sum(hi - lo for lo, hi in est.ci.values())
                widths.append(tw)
            rows.append(R31Row(
                operator="GROUPBY", bound_method=bm.name,
                sample_size=ns, n_trials=n_trials, confidence=0.95,
                algo_coverage=n_cov / n_trials,
                mean_ci_width=float(np.mean(widths))))
            print(f"  GROUPBY {bm.name:<25} n={ns:>4} cov={rows[-1].algo_coverage:.3f} w={rows[-1].mean_ci_width:.1f}")

    return rows


# ==================== R3.2: Audit fraction ablation ====================

@dataclass
class R32Row:
    audit_fraction: float
    sample_size: int
    n_trials: int
    confidence: float
    gt_count: int
    algo_coverage: float
    oracle_ci_coverage: float
    oracle_ci_mean_width: float
    audit_safe_rate: float


def run_r32(n_doc: int, n_trials: int, seed: int) -> List[R32Row]:
    """Audit fraction ablation on FEVER FILTER with real LLM."""
    print("\n=== R3.2: Audit fraction ablation ===")
    api_key = load_api_key(path=APIKEY_FILE)
    wl = load_fever_filter(n_documents=n_doc, split="valid", seed=seed)
    gt_count = wl.true_count

    cheap_inner = OpenAIClient(api_key=api_key, model="gpt-4o-mini")
    cheap = DiskCachedLLMClient(inner=cheap_inner, cache_path=CACHE_PATH)
    oracle_inner = OpenAIClient(api_key=api_key, model="gpt-4o")
    oracle = DiskCachedLLMClient(inner=oracle_inner, cache_path=CACHE_PATH)

    # Prime caches (should be cached from RQ1).
    for doc in wl.documents:
        cheap.filter(wl.predicate, doc)
        oracle.filter(wl.predicate, doc)

    cheap_count = sum(1 for d in wl.documents if bool(cheap.filter(wl.predicate, d).label))

    fractions = [0.05, 0.1, 0.2, 0.3, 0.5]
    sample_sizes = [100, 200]
    rows: List[R32Row] = []

    for af in fractions:
        cfg = AuditConfig(audit_fraction=af, min_agreement_lower=0.80, audit_alpha=0.05)
        for ns in sample_sizes:
            n_algo = 0
            n_oracle = 0
            n_safe = 0
            o_widths = []
            for t in range(n_trials):
                rng = np.random.default_rng(seed + t + int(af * 1000))
                est = vaqp_count(
                    population=wl.documents, predicate=wl.predicate,
                    llm=cheap, sample_size=ns, confidence=0.95,
                    bound_method=BoundMethod.EMPIRICAL_BERNSTEIN, rng=rng,
                    oracle=oracle, audit_config=cfg)
                if est.covers(cheap_count):
                    n_algo += 1
                if est.oracle_ci is not None:
                    if est.oracle_ci[0] <= gt_count <= est.oracle_ci[1]:
                        n_oracle += 1
                    o_widths.append(est.oracle_ci[1] - est.oracle_ci[0])
                if est.audit_report and est.audit_report.verdict is AuditVerdict.SAFE:
                    n_safe += 1

            row = R32Row(
                audit_fraction=af, sample_size=ns, n_trials=n_trials,
                confidence=0.95, gt_count=gt_count,
                algo_coverage=n_algo / n_trials,
                oracle_ci_coverage=n_oracle / n_trials,
                oracle_ci_mean_width=float(np.mean(o_widths)) if o_widths else float("nan"),
                audit_safe_rate=n_safe / n_trials)
            rows.append(row)
            print(f"  af={af:.2f} n={ns:>4} oracle_cov={row.oracle_ci_coverage:.3f} "
                  f"oracle_w={row.oracle_ci_mean_width:.1f} safe={row.audit_safe_rate:.2f}")

    cheap.close()
    oracle.close()
    return rows


# ==================== R3.3: Sample ratio sweep ====================

@dataclass
class R33Row:
    n_population: int
    sample_size: int
    sample_ratio: float
    n_trials: int
    confidence: float
    algo_coverage: float
    mean_ci_width: float
    relative_ci_width: float


def run_r33(n_doc: int, n_trials: int, seed: int) -> List[R33Row]:
    """Sample ratio n/N sweep on mock FILTER."""
    print("\n=== R3.3: Sample ratio sweep ===")
    from vaqp.data import make_review_workload
    wl = make_review_workload(n_documents=n_doc, target_proportion=0.3, seed=seed)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    llm = MockLLMClient(label_fn=label_fn)
    truth = wl.true_count

    ratios = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80]
    rows: List[R33Row] = []

    for ratio in ratios:
        ns = max(10, int(round(ratio * n_doc)))
        n_cov = 0
        widths = []
        for t in range(n_trials):
            est = vaqp_count(
                population=wl.documents, predicate=wl.predicate,
                llm=llm, sample_size=ns, confidence=0.95,
                bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
                rng=np.random.default_rng(seed + t))
            if est.covers(truth):
                n_cov += 1
            widths.append(est.ci_width)
        mw = float(np.mean(widths))
        row = R33Row(
            n_population=n_doc, sample_size=ns,
            sample_ratio=ns / n_doc, n_trials=n_trials,
            confidence=0.95, algo_coverage=n_cov / n_trials,
            mean_ci_width=mw,
            relative_ci_width=mw / truth if truth > 0 else float("nan"))
        rows.append(row)
        print(f"  n/N={ratio:.2f} n={ns:>4} cov={row.algo_coverage:.3f} "
              f"w={mw:.1f} rel_w={row.relative_ci_width:.3f}")

    return rows


# ==================== R3.4: Number of classes K ====================

@dataclass
class R34Row:
    n_classes: int
    sample_size: int
    n_trials: int
    confidence: float
    joint_coverage: float
    mean_total_ci_width: float


def run_r34(n_doc: int, n_trials: int, seed: int) -> List[R34Row]:
    """Number of classes K ablation for GROUPBY Bonferroni."""
    print("\n=== R3.4: Number of classes K ===")
    rows: List[R34Row] = []
    sample_sizes = [100, 200, 500]

    for K in [2, 3, 4, 6, 8]:
        # Build a K-class workload via synthetic.
        classes = [f"class_{i}" for i in range(K)]
        dist = {c: 1.0 / K for c in classes}
        wl = make_sentiment_workload(
            n_documents=n_doc,
            classes=tuple(classes),
            target_distribution=dist,
            seed=seed + K)
        llm = MockLLMClient(
            label_fn=lambda _p, _d: False,
            classify_fn=sentiment_label_fn(wl))
        gt = wl.true_counts

        for ns in sample_sizes:
            n_cov = 0
            widths = []
            for t in range(n_trials):
                est = vaqp_groupby(
                    population=wl.documents, predicate=wl.predicate,
                    classes=classes, llm=llm,
                    sample_size=ns, confidence=0.95,
                    bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
                    rng=np.random.default_rng(seed + t))
                if est.covers({c: float(v) for c, v in gt.items()}):
                    n_cov += 1
                tw = sum(hi - lo for lo, hi in est.ci.values())
                widths.append(tw)
            row = R34Row(
                n_classes=K, sample_size=ns, n_trials=n_trials,
                confidence=0.95, joint_coverage=n_cov / n_trials,
                mean_total_ci_width=float(np.mean(widths)))
            rows.append(row)
            print(f"  K={K} n={ns:>4} cov={row.joint_coverage:.3f} "
                  f"total_w={row.mean_total_ci_width:.1f}")

    return rows


# ==================== Main ====================

def _write_csv(rows, cls, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fn = [f.name for f in fields(cls)]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fn)
        w.writeheader()
        for r in rows:
            w.writerow({f: getattr(r, f) for f in fn})
    print(f"  >>> Wrote {len(rows)} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ3 Ablation")
    parser.add_argument("--n_documents", type=int, default=2000)
    parser.add_argument("--n_trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", type=str, default="all",
                        help="Run only one sub-experiment: r3.1, r3.2, r3.3, r3.4")
    args = parser.parse_args()

    t0 = time.perf_counter()
    run = args.only.lower()

    if run in ("all", "r3.1"):
        rows = run_r31(args.n_documents, args.n_trials, args.seed)
        _write_csv(rows, R31Row, RESULTS / "r3_bounds.csv")

    if run in ("all", "r3.2"):
        rows = run_r32(min(args.n_documents, 1000), min(args.n_trials, 200), args.seed)
        _write_csv(rows, R32Row, RESULTS / "r3_audit.csv")

    if run in ("all", "r3.3"):
        rows = run_r33(args.n_documents, args.n_trials, args.seed)
        _write_csv(rows, R33Row, RESULTS / "r3_sample_ratio.csv")

    if run in ("all", "r3.4"):
        rows = run_r34(args.n_documents, args.n_trials, args.seed)
        _write_csv(rows, R34Row, RESULTS / "r3_classes.csv")

    print(f"\nRQ3 wall-clock: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
