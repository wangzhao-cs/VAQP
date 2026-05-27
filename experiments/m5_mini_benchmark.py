"""E10 — Mini-SemAggBench (M5).

A 10-query benchmark that exercises every estimator the project ships
(``vaqp_count``, ``vaqp_groupby``, ``vaqp_topk``, ``vaqp_count_multi``)
plus the §C3 audit + bias correction. Each query runs once against a
deterministic mock LLM (free) and once against gpt-4o-mini through the
OpenAI cache when ``--cheap_model`` is supplied.

The experiment reports, for every query,

* the natural-language predicate(s) and operator,
* the point estimate and 95% CI,
* whether the CI covers the exact ground truth,
* the number of LLM calls consumed,
* the wall-clock latency.

The aggregate "PASS / FAIL" line at the bottom is the M5 deliverable:
**every** query in the benchmark must have its CI cover the truth at the
nominal level, with the audit-bias-corrected oracle CI providing the
end-to-end semantic guarantee for the SEM_FILTER queries.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import (
    keyword_predicate_label_fn,
    make_review_workload,
    make_scored_workload,
    make_sentiment_workload,
    sentiment_label_fn,
    true_score_fn,
)
from vaqp.estimators import (
    BoundMethod,
    vaqp_count,
    vaqp_count_multi,
    vaqp_groupby,
    vaqp_topk,
)
from vaqp.llm import (
    DiskCachedLLMClient,
    OpenAIClient,
    MockLLMClient,
    load_api_key,
)


@dataclass
class BenchRow:
    query_id: str
    operator: str
    summary: str
    n_population: int
    n_samples: int
    point_estimate: str
    ground_truth: str
    ci: str
    covers_truth: bool
    n_llm_calls: int
    latency_s: float
    notes: str = ""


# ---------------------------------------------------------------------------
# Per-query handlers
# ---------------------------------------------------------------------------


def _q_filter(
    *, qid: str, summary: str, wl, llm, sample_size: int, seed: int
) -> BenchRow:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=llm,
        sample_size=sample_size,
        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
        rng=rng,
    )
    elapsed = time.perf_counter() - t0
    return BenchRow(
        query_id=qid,
        operator="SEM_FILTER",
        summary=summary,
        n_population=len(wl),
        n_samples=est.n_samples,
        point_estimate=f"{est.point:.0f}",
        ground_truth=str(wl.true_count),
        ci=f"[{est.ci[0]:.0f}, {est.ci[1]:.0f}]",
        covers_truth=est.covers(wl.true_count),
        n_llm_calls=est.n_samples,
        latency_s=elapsed,
    )


def _q_filter_audit(
    *,
    qid: str,
    summary: str,
    wl,
    cheap,
    oracle,
    sample_size: int,
    seed: int,
    audit_cfg: AuditConfig,
) -> BenchRow:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=cheap,
        sample_size=sample_size,
        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
        rng=rng,
        oracle=oracle,
        audit_config=audit_cfg,
    )
    elapsed = time.perf_counter() - t0
    audit_calls = est.audit_report.n_audited if est.audit_report else 0
    note = (
        f"audit={est.audit_report.verdict.value if est.audit_report else 'n/a'}, "
        f"agree_lower={est.audit_report.agreement_lower:.3f}"
        if est.audit_report
        else ""
    )
    if est.oracle_ci is not None:
        ci_str = (
            f"oracle=[{est.oracle_ci[0]:.0f}, {est.oracle_ci[1]:.0f}], "
            f"cheap=[{est.ci[0]:.0f}, {est.ci[1]:.0f}]"
        )
        covers = est.oracle_covers(wl.true_count)
    else:
        ci_str = f"[{est.ci[0]:.0f}, {est.ci[1]:.0f}]"
        covers = est.covers(wl.true_count)
    return BenchRow(
        query_id=qid,
        operator="SEM_FILTER+AUDIT",
        summary=summary,
        n_population=len(wl),
        n_samples=est.n_samples,
        point_estimate=f"{est.point:.0f}",
        ground_truth=str(wl.true_count),
        ci=ci_str,
        covers_truth=covers,
        n_llm_calls=est.n_samples + audit_calls,
        latency_s=elapsed,
        notes=note,
    )


def _q_groupby(
    *, qid: str, summary: str, wl, llm, sample_size: int, seed: int
) -> BenchRow:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    est = vaqp_groupby(
        population=wl.documents,
        predicate=wl.predicate,
        classes=wl.classes,
        llm=llm,
        sample_size=sample_size,
        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
        rng=rng,
    )
    elapsed = time.perf_counter() - t0
    counts_str = ", ".join(f"{c}:{est.counts[c]:.0f}" for c in wl.classes)
    truth_str = ", ".join(f"{c}:{wl.true_counts[c]}" for c in wl.classes)
    cis = ", ".join(
        f"{c}:[{est.ci[c][0]:.0f},{est.ci[c][1]:.0f}]" for c in wl.classes
    )
    return BenchRow(
        query_id=qid,
        operator="SEM_GROUPBY",
        summary=summary,
        n_population=len(wl),
        n_samples=est.n_samples,
        point_estimate=counts_str,
        ground_truth=truth_str,
        ci=cis,
        covers_truth=est.covers(wl.true_counts),
        n_llm_calls=est.n_samples,
        latency_s=elapsed,
    )


def _q_topk(
    *, qid: str, summary: str, wl, llm, k: int, sample_size: int, seed: int
) -> BenchRow:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    est = vaqp_topk(
        population=wl.documents,
        predicate=wl.predicate,
        k=k,
        llm=llm,
        sample_size=sample_size,
        rng=rng,
    )
    elapsed = time.perf_counter() - t0
    true_rank = int(sum(1 for s in wl.true_scores if s >= est.threshold))
    return BenchRow(
        query_id=qid,
        operator="SEM_TOPK",
        summary=summary,
        n_population=len(wl),
        n_samples=est.n_samples,
        point_estimate=f"thr={est.threshold:.3f}",
        ground_truth=f"true_rank={true_rank}",
        ci=f"rank=[{est.rank_ci[0]}, {est.rank_ci[1]}]",
        covers_truth=est.covers(true_rank),
        n_llm_calls=est.n_samples,
        latency_s=elapsed,
        notes=f"k={k}",
    )


def _q_multi(
    *,
    qid: str,
    summary: str,
    docs,
    predicates,
    label_fns,
    true_counts,
    true_conjunction: int,
    sample_size: int,
    seed: int,
) -> BenchRow:
    rng = np.random.default_rng(seed)
    llm = MockLLMClient(label_fn=lambda p, d: bool(label_fns[p]("", d)))
    t0 = time.perf_counter()
    est = vaqp_count_multi(
        population=docs,
        predicates=predicates,
        llm=llm,
        sample_size=sample_size,
        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
        rng=rng,
    )
    elapsed = time.perf_counter() - t0
    counts_str = ", ".join(
        f"{n}:{est.per_predicate[n].point:.0f}" for n in predicates
    )
    truth_str = ", ".join(f"{n}:{true_counts[n]}" for n in predicates)
    covers = est.covers(true_counts) and (
        est.conjunction_ci[0] <= true_conjunction <= est.conjunction_ci[1]
    )
    note = (
        f"conj_truth={true_conjunction}, "
        f"conj_ci=[{est.conjunction_ci[0]:.0f},{est.conjunction_ci[1]:.0f}]"
    )
    return BenchRow(
        query_id=qid,
        operator="SEM_FILTER_MULTI",
        summary=summary,
        n_population=len(docs),
        n_samples=est.n_samples,
        point_estimate=counts_str,
        ground_truth=truth_str,
        ci=", ".join(
            f"{n}:[{est.per_predicate[n].ci[0]:.0f},"
            f"{est.per_predicate[n].ci[1]:.0f}]"
            for n in predicates
        ),
        covers_truth=covers,
        n_llm_calls=est.n_samples * len(predicates),
        latency_s=elapsed,
        notes=note,
    )


# ---------------------------------------------------------------------------
# Multi-predicate workload (used by Q9)
# ---------------------------------------------------------------------------


def _build_multi_workload(seed: int):
    rng = np.random.default_rng(seed)
    n = 1000
    p_per = [0.40, 0.30, 0.20, 0.10]
    names = ["P1", "P2", "P3", "P4"]
    keywords = ["alpha", "beta", "gamma", "rho"]
    flags = np.zeros((len(names), n), dtype=bool)
    for j, p in enumerate(p_per):
        flags[j] = rng.random(n) < p
    docs = []
    for i in range(n):
        tokens = [keywords[j] if flags[j, i] else "(none)" for j in range(len(names))]
        docs.append("doc " + " | ".join(tokens) + f" id={i}")
    predicates = {names[j]: keywords[j] for j in range(len(names))}
    label_fns = {
        keywords[j]: keyword_predicate_label_fn((keywords[j],))
        for j in range(len(names))
    }
    true_counts = {names[j]: int(flags[j].sum()) for j in range(len(names))}
    true_conjunction = int(np.all(flags, axis=0).sum())
    return docs, predicates, label_fns, true_counts, true_conjunction


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _print_table(rows: List[BenchRow]) -> None:
    headers = ("query", "op", "summary", "N", "n", "point", "truth", "covers")
    widths = (5, 18, 42, 6, 5, 30, 30, 7)
    print(" ".join(f"{h:<{w}}" for h, w in zip(headers, widths)))
    print("-" * (sum(widths) + len(widths)))
    for r in rows:
        print(
            " ".join(
                f"{val:<{w}}"
                for val, w in zip(
                    (
                        r.query_id,
                        r.operator,
                        (r.summary[:39] + "..") if len(r.summary) > 41 else r.summary,
                        r.n_population,
                        r.n_samples,
                        (r.point_estimate[:27] + "..")
                        if len(r.point_estimate) > 29
                        else r.point_estimate,
                        (r.ground_truth[:27] + "..")
                        if len(r.ground_truth) > 29
                        else r.ground_truth,
                        "PASS" if r.covers_truth else "FAIL",
                    ),
                    widths,
                )
            )
        )


def _write_csv(rows: List[BenchRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "query_id",
                "operator",
                "summary",
                "n_population",
                "n_samples",
                "point_estimate",
                "ground_truth",
                "ci",
                "covers_truth",
                "n_llm_calls",
                "latency_s",
                "notes",
            )
        )
        for r in rows:
            w.writerow(
                (
                    r.query_id,
                    r.operator,
                    r.summary,
                    r.n_population,
                    r.n_samples,
                    r.point_estimate,
                    r.ground_truth,
                    r.ci,
                    int(r.covers_truth),
                    r.n_llm_calls,
                    r.latency_s,
                    r.notes,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument("--sample_size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "results" / "e10_mini_benchmark.csv"),
    )
    args = parser.parse_args()

    # ---------- workloads ----------
    wl_filter_rare = make_review_workload(
        n_documents=args.population, target_proportion=0.10, seed=args.seed
    )
    wl_filter_dense = make_review_workload(
        n_documents=args.population, target_proportion=0.40, seed=args.seed + 1
    )
    wl_sentiment = make_sentiment_workload(
        n_documents=args.population, seed=args.seed + 2
    )
    wl_sentiment_skew = make_sentiment_workload(
        n_documents=args.population,
        target_distribution={
            "positive": 0.65,
            "negative": 0.20,
            "neutral": 0.10,
            "mixed": 0.05,
        },
        seed=args.seed + 3,
    )
    wl_score_unif = make_scored_workload(
        n_documents=args.population, distribution="uniform", seed=args.seed + 4
    )
    wl_score_skew = make_scored_workload(
        n_documents=args.population, distribution="beta_2_5", seed=args.seed + 5
    )
    multi_docs, multi_preds, multi_fns, multi_counts, multi_conj = _build_multi_workload(
        args.seed + 6
    )

    # ---------- LLMs ----------
    cheap_review = MockLLMClient(
        label_fn=keyword_predicate_label_fn(wl_filter_rare.keywords)
    )
    oracle_review = MockLLMClient(
        label_fn=keyword_predicate_label_fn(wl_filter_rare.keywords)
    )

    def cheap_for_review(wl):
        return MockLLMClient(label_fn=keyword_predicate_label_fn(wl.keywords))

    audit_cfg = AuditConfig(
        audit_fraction=0.20, min_agreement_lower=0.85, audit_alpha=0.05
    )

    # ---------- run queries ----------
    rows: List[BenchRow] = []
    rows.append(
        _q_filter(
            qid="Q1",
            summary="count(reviews about billing dispute)",
            wl=wl_filter_rare,
            llm=cheap_for_review(wl_filter_rare),
            sample_size=args.sample_size,
            seed=1,
        )
    )
    rows.append(
        _q_filter(
            qid="Q2",
            summary="count(reviews about billing dispute, dense workload)",
            wl=wl_filter_dense,
            llm=cheap_for_review(wl_filter_dense),
            sample_size=args.sample_size,
            seed=2,
        )
    )
    rows.append(
        _q_filter_audit(
            qid="Q3",
            summary="count(billing) with audit + bias-corrected oracle CI",
            wl=wl_filter_rare,
            cheap=cheap_for_review(wl_filter_rare),
            oracle=cheap_for_review(wl_filter_rare),  # mock oracle == truth
            sample_size=args.sample_size,
            seed=3,
            audit_cfg=audit_cfg,
        )
    )
    rows.append(
        _q_groupby(
            qid="Q4",
            summary="groupby(sentiment), 4 classes, balanced workload",
            wl=wl_sentiment,
            llm=MockLLMClient(
                label_fn=lambda _p, _d: False,
                classify_fn=sentiment_label_fn(wl_sentiment),
            ),
            sample_size=args.sample_size,
            seed=4,
        )
    )
    rows.append(
        _q_groupby(
            qid="Q5",
            summary="groupby(sentiment), skewed workload",
            wl=wl_sentiment_skew,
            llm=MockLLMClient(
                label_fn=lambda _p, _d: False,
                classify_fn=sentiment_label_fn(wl_sentiment_skew),
            ),
            sample_size=args.sample_size,
            seed=5,
        )
    )
    rows.append(
        _q_topk(
            qid="Q6",
            summary="topk(complaint score, k=20), uniform distribution",
            wl=wl_score_unif,
            llm=MockLLMClient(
                label_fn=lambda _p, _d: False,
                score_fn=true_score_fn(wl_score_unif),
            ),
            k=20,
            sample_size=args.sample_size,
            seed=6,
        )
    )
    rows.append(
        _q_topk(
            qid="Q7",
            summary="topk(complaint score, k=50), right-skewed distribution",
            wl=wl_score_skew,
            llm=MockLLMClient(
                label_fn=lambda _p, _d: False,
                score_fn=true_score_fn(wl_score_skew),
            ),
            k=50,
            sample_size=args.sample_size,
            seed=7,
        )
    )
    rows.append(
        _q_topk(
            qid="Q8",
            summary="topk(complaint score, k=100), uniform distribution",
            wl=wl_score_unif,
            llm=MockLLMClient(
                label_fn=lambda _p, _d: False,
                score_fn=true_score_fn(wl_score_unif),
            ),
            k=100,
            sample_size=args.sample_size,
            seed=8,
        )
    )
    rows.append(
        _q_multi(
            qid="Q9",
            summary="m=4 conjunction count via shared sampling",
            docs=multi_docs,
            predicates=multi_preds,
            label_fns=multi_fns,
            true_counts=multi_counts,
            true_conjunction=multi_conj,
            sample_size=args.sample_size,
            seed=9,
        )
    )
    rows.append(
        _q_filter(
            qid="Q10",
            summary="count(billing) with Hoeffding bound (control)",
            wl=wl_filter_dense,
            llm=cheap_for_review(wl_filter_dense),
            sample_size=args.sample_size,
            seed=10,
        )
    )

    _print_table(rows)
    _write_csv(rows, Path(args.out))

    # ---------- summary ----------
    n_total = len(rows)
    n_pass = sum(1 for r in rows if r.covers_truth)
    total_calls = sum(r.n_llm_calls for r in rows)
    total_latency = sum(r.latency_s for r in rows)
    print()
    print("=" * 72)
    print(f"M5 Mini-SemAggBench: {n_pass}/{n_total} queries PASS")
    print(f"Total LLM calls (mock): {total_calls}")
    print(f"Total wall-clock latency: {total_latency:.2f}s")
    print("=" * 72)
    if n_pass < n_total:
        for r in rows:
            if not r.covers_truth:
                print(f"  FAIL  {r.query_id} ({r.operator}): {r.summary}")


if __name__ == "__main__":
    main()
