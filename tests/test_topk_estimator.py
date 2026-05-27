"""Unit tests for ``vaqp.estimators.vaqp_topk`` (M2)."""

from __future__ import annotations

import numpy as np
import pytest

from vaqp.audit.verifier import AuditConfig
from vaqp.data import make_scored_workload, true_score_fn
from vaqp.estimators import vaqp_topk
from vaqp.llm import MockLLMClient


def _build(workload):
    return MockLLMClient(
        label_fn=lambda _p, _d: False,
        score_fn=true_score_fn(workload),
    )


def test_topk_smoke_uniform():
    wl = make_scored_workload(n_documents=500, distribution="uniform", seed=0)
    llm = _build(wl)
    est = vaqp_topk(
        population=wl.documents,
        predicate=wl.predicate,
        k=20,
        llm=llm,
        sample_size=100,
        rng=np.random.default_rng(1),
    )
    assert len(est.top_indices) == len(est.top_scores)
    assert len(est.top_indices) <= 20
    assert all(0 <= i < len(wl) for i in est.top_indices)
    # Returned scores are sorted descending.
    assert est.top_scores == sorted(est.top_scores, reverse=True)
    rank_low, rank_high = est.rank_ci
    assert 1 <= rank_low <= rank_high <= len(wl)


def test_topk_rejects_invalid_k():
    wl = make_scored_workload(n_documents=100, seed=1)
    llm = _build(wl)
    with pytest.raises(ValueError):
        vaqp_topk(
            population=wl.documents,
            predicate=wl.predicate,
            k=0,
            llm=llm,
            sample_size=20,
        )
    with pytest.raises(ValueError):
        vaqp_topk(
            population=wl.documents,
            predicate=wl.predicate,
            k=200,  # > population size
            llm=llm,
            sample_size=20,
        )


def test_topk_rank_ci_covers_true_rank():
    """The rank CI of the threshold should cover the true rank with high probability."""
    n_pop = 1000
    wl = make_scored_workload(n_documents=n_pop, distribution="uniform", seed=2)
    llm = _build(wl)
    confidence = 0.95
    k = 50
    n_trials = 300
    n_covered = 0
    for trial in range(n_trials):
        est = vaqp_topk(
            population=wl.documents,
            predicate=wl.predicate,
            k=k,
            llm=llm,
            sample_size=200,
            confidence=confidence,
            rng=np.random.default_rng(1000 + trial),
        )
        # Compute the *true* rank of the threshold in the population:
        # number of population documents whose true score is >= threshold.
        true_rank = int(sum(1 for s in wl.true_scores if s >= est.threshold))
        if est.covers(true_rank):
            n_covered += 1
    coverage = n_covered / n_trials
    assert coverage >= 0.92, f"rank-CI coverage {coverage:.3f} < 0.92"


def test_topk_skewed_distribution():
    """Same coverage must hold under a skewed (Beta) score distribution."""
    n_pop = 1000
    wl = make_scored_workload(n_documents=n_pop, distribution="beta_2_5", seed=3)
    llm = _build(wl)
    n_trials = 200
    n_covered = 0
    for trial in range(n_trials):
        est = vaqp_topk(
            population=wl.documents,
            predicate=wl.predicate,
            k=30,
            llm=llm,
            sample_size=150,
            rng=np.random.default_rng(2000 + trial),
        )
        true_rank = int(sum(1 for s in wl.true_scores if s >= est.threshold))
        if est.covers(true_rank):
            n_covered += 1
    coverage = n_covered / n_trials
    assert coverage >= 0.92


def test_topk_threshold_decreases_with_larger_k():
    """Increasing k should not increase the threshold."""
    wl = make_scored_workload(n_documents=1000, distribution="uniform", seed=4)
    llm = _build(wl)
    rng_seed = 42
    e_small = vaqp_topk(
        population=wl.documents,
        predicate=wl.predicate,
        k=10,
        llm=llm,
        sample_size=200,
        rng=np.random.default_rng(rng_seed),
    )
    e_large = vaqp_topk(
        population=wl.documents,
        predicate=wl.predicate,
        k=200,
        llm=llm,
        sample_size=200,
        rng=np.random.default_rng(rng_seed),
    )
    assert e_large.threshold <= e_small.threshold


def test_topk_oracle_ci_present_when_audit_runs():
    """When oracle + audit_config are provided, oracle_rank_ci should exist."""
    wl = make_scored_workload(n_documents=500, distribution="uniform", seed=10)
    cheap = _build(wl)
    oracle = _build(wl)  # perfect oracle == cheap in mock mode
    audit_cfg = AuditConfig(audit_fraction=0.2, min_agreement_lower=0.8, audit_alpha=0.05)
    est = vaqp_topk(
        population=wl.documents,
        predicate=wl.predicate,
        k=20,
        llm=cheap,
        sample_size=100,
        confidence=0.95,
        rng=np.random.default_rng(99),
        oracle=oracle,
        audit_config=audit_cfg,
    )
    assert est.audit_report is not None
    assert est.oracle_rank_ci is not None
    assert est.oracle_confidence is not None
    # Oracle CI should be at least as wide as cheap CI.
    assert est.oracle_rank_ci[0] <= est.rank_ci[0]
    assert est.oracle_rank_ci[1] >= est.rank_ci[1]
    # With perfect agreement, audit should report 100% agreement rate.
    # Note: oracle_rank_ci is still wider than rank_ci because the CP
    # lower bound on agreement is < 1.0 for finite audit samples.
    assert est.audit_report.agreement_rate == 1.0


def test_topk_oracle_ci_widens_under_disagreement():
    """A noisy oracle should produce a wider oracle rank CI."""
    wl = make_scored_workload(n_documents=500, distribution="uniform", seed=11)
    cheap = _build(wl)
    # Oracle adds noise → disagreements at threshold.
    noisy_oracle = MockLLMClient(
        label_fn=lambda _p, _d: False,
        score_fn=lambda p, d: max(0.0, min(1.0,
            true_score_fn(wl)(p, d) + 0.3 * (hash(d) % 100 - 50) / 100)),
    )
    audit_cfg = AuditConfig(audit_fraction=0.3, min_agreement_lower=0.5, audit_alpha=0.05)
    est = vaqp_topk(
        population=wl.documents,
        predicate=wl.predicate,
        k=20,
        llm=cheap,
        sample_size=100,
        confidence=0.95,
        rng=np.random.default_rng(77),
        oracle=noisy_oracle,
        audit_config=audit_cfg,
    )
    assert est.oracle_rank_ci is not None
    # Oracle CI must be at least as wide as cheap CI.
    oracle_width = est.oracle_rank_ci[1] - est.oracle_rank_ci[0]
    cheap_width = est.rank_ci[1] - est.rank_ci[0]
    assert oracle_width >= cheap_width


def test_topk_oracle_ci_coverage():
    """Bias-corrected oracle rank CI should cover the true oracle rank."""
    n_pop = 1000
    wl = make_scored_workload(n_documents=n_pop, distribution="uniform", seed=20)
    cheap = _build(wl)
    # Slightly noisy oracle.
    noisy_oracle = MockLLMClient(
        label_fn=lambda _p, _d: False,
        score_fn=lambda p, d: max(0.0, min(1.0,
            true_score_fn(wl)(p, d) + 0.15 * (hash(d) % 100 - 50) / 100)),
    )
    audit_cfg = AuditConfig(audit_fraction=0.2, min_agreement_lower=0.5, audit_alpha=0.05)

    n_trials = 200
    n_covered = 0
    for trial in range(n_trials):
        est = vaqp_topk(
            population=wl.documents,
            predicate=wl.predicate,
            k=50,
            llm=cheap,
            sample_size=200,
            confidence=0.95,
            rng=np.random.default_rng(3000 + trial),
            oracle=noisy_oracle,
            audit_config=audit_cfg,
        )
        # True oracle rank: population docs with oracle_score >= threshold.
        oracle_scores = [
            max(0.0, min(1.0, wl.true_scores[i] + 0.15 * (hash(wl.documents[i]) % 100 - 50) / 100))
            for i in range(n_pop)
        ]
        true_oracle_rank = sum(1 for s in oracle_scores if s >= est.threshold)
        if est.oracle_covers(true_oracle_rank):
            n_covered += 1
    coverage = n_covered / n_trials
    # Target: 0.95 - 0.05 = 0.90 (union bound). Allow some slack.
    assert coverage >= 0.85, f"oracle rank-CI coverage {coverage:.3f} < 0.85"
