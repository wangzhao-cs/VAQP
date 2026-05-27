"""Unit + statistical tests for ``vaqp_count``."""

from __future__ import annotations

import numpy as np
import pytest

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import keyword_predicate_label_fn, make_review_workload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import CachedLLMClient, MockLLMClient, NoisyMockLLMClient


def _build(workload):
    label_fn = keyword_predicate_label_fn(workload.keywords)
    return CachedLLMClient(inner=MockLLMClient(label_fn=label_fn))


# ---------------------------------------------------------------------------
# Sanity / invariants
# ---------------------------------------------------------------------------


def test_estimate_in_population_range():
    wl = make_review_workload(n_documents=1000, target_proportion=0.3, seed=0)
    llm = _build(wl)
    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=llm,
        sample_size=200,
        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
        rng=np.random.default_rng(0),
    )
    assert 0.0 <= est.point <= len(wl)
    assert 0.0 <= est.ci[0] <= est.ci[1] <= len(wl)
    assert est.confidence == 0.95
    assert est.n_samples == 200
    assert est.audit_report is None


def test_full_sample_recovers_truth_exactly():
    wl = make_review_workload(n_documents=200, target_proportion=0.4, seed=1)
    llm = _build(wl)
    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=llm,
        sample_size=len(wl),
        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
        rng=np.random.default_rng(0),
    )
    # With n = N the point estimate must match the truth (mock LLM is exact).
    assert est.point == pytest.approx(wl.true_count, rel=1e-9)
    # The CI may still have non-zero width because the bound formula is a
    # statistical bound, not a finite-population correction (M2).
    assert est.ci[0] <= wl.true_count <= est.ci[1]


@pytest.mark.parametrize(
    "bm",
    [
        BoundMethod.HOEFFDING,
        BoundMethod.EMPIRICAL_BERNSTEIN,
        BoundMethod.CLOPPER_PEARSON,
    ],
)
def test_all_bound_methods_runnable(bm):
    wl = make_review_workload(n_documents=500, target_proportion=0.2, seed=2)
    llm = _build(wl)
    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=llm,
        sample_size=100,
        bound_method=bm,
        rng=np.random.default_rng(3),
    )
    assert est.bound_method is bm


def test_input_validation():
    wl = make_review_workload(n_documents=100, target_proportion=0.2, seed=4)
    llm = _build(wl)
    with pytest.raises(ValueError):
        vaqp_count(
            population=wl.documents,
            predicate=wl.predicate,
            llm=llm,
            sample_size=1,  # too small
        )
    with pytest.raises(ValueError):
        vaqp_count(
            population=wl.documents,
            predicate=wl.predicate,
            llm=llm,
            sample_size=10_000,  # too large
        )
    with pytest.raises(ValueError):
        vaqp_count(
            population=wl.documents,
            predicate=wl.predicate,
            llm=llm,
            sample_size=50,
            confidence=1.5,  # invalid
        )


# ---------------------------------------------------------------------------
# Coverage smoke test (small but meaningful: 200 trials, p = 0.2, n = 200)
# ---------------------------------------------------------------------------


def test_empirical_coverage_is_close_to_nominal():
    """A small Monte-Carlo coverage check.

    With 200 trials the standard error of the empirical coverage rate is
    sqrt(0.95 * 0.05 / 200) ≈ 0.015, so we accept anything in [0.90, 1.0]
    as evidence the bound is valid (it is allowed to be conservative).
    """
    wl = make_review_workload(n_documents=2000, target_proportion=0.2, seed=5)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    llm = CachedLLMClient(inner=MockLLMClient(label_fn=label_fn))

    n_trials = 200
    n_covered = 0
    for trial in range(n_trials):
        rng = np.random.default_rng(1000 + trial)
        est = vaqp_count(
            population=wl.documents,
            predicate=wl.predicate,
            llm=llm,
            sample_size=300,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=rng,
        )
        if est.covers(wl.true_count):
            n_covered += 1

    coverage = n_covered / n_trials
    assert coverage >= 0.90, (
        f"empirical coverage {coverage:.3f} below 0.90 threshold"
    )


# ---------------------------------------------------------------------------
# Audit integration
# ---------------------------------------------------------------------------


def test_audit_safe_for_correct_oracle_and_cheap():
    wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=6)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    cheap = MockLLMClient(label_fn=label_fn)
    oracle = MockLLMClient(label_fn=label_fn)
    cfg = AuditConfig(audit_fraction=0.2, min_agreement_lower=0.85)

    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=cheap,
        sample_size=200,
        rng=np.random.default_rng(7),
        oracle=oracle,
        audit_config=cfg,
    )
    assert est.audit_report is not None
    assert est.audit_report.verdict is AuditVerdict.SAFE
    assert est.audit_report.agreement_rate == 1.0


def test_audit_unsafe_for_noisy_cheap_llm():
    wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=8)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    cheap = NoisyMockLLMClient(
        label_fn=label_fn, flip_prob=0.4, rng=np.random.default_rng(9)
    )
    oracle = MockLLMClient(label_fn=label_fn)
    cfg = AuditConfig(audit_fraction=0.3, min_agreement_lower=0.85)

    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=cheap,
        sample_size=200,
        rng=np.random.default_rng(10),
        oracle=oracle,
        audit_config=cfg,
    )
    assert est.audit_report is not None
    assert est.audit_report.verdict is AuditVerdict.UNSAFE
    assert est.audit_report.agreement_rate < 0.85


# ---------------------------------------------------------------------------
# Bias-corrected oracle CI (§C3 extension)
# ---------------------------------------------------------------------------


def test_oracle_ci_absent_without_audit():
    """Without an audit, ``oracle_ci`` is None and ``oracle_covers`` is False."""
    wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=11)
    llm = _build(wl)
    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=llm,
        sample_size=100,
        rng=np.random.default_rng(0),
    )
    assert est.oracle_ci is None
    assert est.oracle_confidence is None
    assert est.oracle_covers(wl.true_count) is False


def test_oracle_ci_wraps_cheap_ci_when_audit_runs():
    """``oracle_ci`` must be at least as wide as ``ci`` (it's ``ci`` plus bias)."""
    wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=12)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    cheap = MockLLMClient(label_fn=label_fn)
    oracle = MockLLMClient(label_fn=label_fn)
    cfg = AuditConfig(audit_fraction=0.2, min_agreement_lower=0.85)

    est = vaqp_count(
        population=wl.documents,
        predicate=wl.predicate,
        llm=cheap,
        sample_size=200,
        rng=np.random.default_rng(13),
        oracle=oracle,
        audit_config=cfg,
    )
    assert est.oracle_ci is not None
    assert est.oracle_ci[0] <= est.ci[0]
    assert est.oracle_ci[1] >= est.ci[1]
    # Clipped to population range.
    assert est.oracle_ci[0] >= 0.0
    assert est.oracle_ci[1] <= len(wl)
    # Confidence is reduced by audit_alpha via union bound.
    assert est.oracle_confidence is not None
    assert est.oracle_confidence <= 0.95
    assert est.oracle_confidence >= 0.85


def test_oracle_ci_recovers_systematic_bias_failure_mode():
    """End-to-end test of the §C3 bias correction.

    Construct a setting where the cheap LLM has high *per-call* agreement
    with the oracle but a large *systematic* count bias. Without the
    correction the cheap CI fails to cover the oracle truth. With the
    correction the wider oracle CI does cover it.
    """
    rng_global = np.random.default_rng(42)
    n = 1000
    # Workload labels: 60% positive.
    truth = (rng_global.random(n) < 0.60).astype(bool)
    documents = [f"doc-{i}" for i in range(n)]
    predicate = "true predicate"

    oracle_labels = truth.copy()

    # Cheap labels: deterministic systematic bias. We flip a fixed
    # *positive subset* of the documents to negative (i.e. cheap
    # under-counts), with no random component. Per-call agreement will be
    # high but the count gap will be large.
    cheap_labels = oracle_labels.copy()
    pos_idx = np.where(oracle_labels)[0]
    n_to_flip = int(0.4 * len(pos_idx))  # flip 40% of true positives -> negative
    cheap_labels[pos_idx[:n_to_flip]] = False

    # Per-call agreement on full population.
    full_agreement = float((cheap_labels == oracle_labels).mean())
    cheap_full_count = int(cheap_labels.sum())
    oracle_full_count = int(oracle_labels.sum())
    assert full_agreement > 0.75
    assert oracle_full_count - cheap_full_count > 50  # genuine bias

    # Wrap label arrays as a stateful "LLM" via MockLLMClient.
    cheap_lookup = {documents[i]: bool(cheap_labels[i]) for i in range(n)}
    oracle_lookup = {documents[i]: bool(oracle_labels[i]) for i in range(n)}
    cheap = MockLLMClient(label_fn=lambda _p, d: cheap_lookup[d])
    oracle = MockLLMClient(label_fn=lambda _p, d: oracle_lookup[d])

    # Audit threshold is set well below the true per-call agreement rate
    # (~0.76) and the audit examines ``audit_fraction * sample_size`` docs;
    # we want the threshold loose enough that most trials are SAFE so the
    # post-condition "cov_oracle restored when SAFE" can be measured with
    # adequate sample size.
    cfg = AuditConfig(audit_fraction=0.3, min_agreement_lower=0.60)

    n_trials = 100
    n_cheap_cov = 0
    n_oracle_cov = 0
    n_safe = 0
    n_safe_and_oracle_cov = 0
    n_safe_and_cheap_cov = 0
    for trial in range(n_trials):
        rng = np.random.default_rng(1000 + trial)
        est = vaqp_count(
            population=documents,
            predicate=predicate,
            llm=cheap,
            sample_size=500,
            rng=rng,
            oracle=oracle,
            audit_config=cfg,
        )
        if est.covers(cheap_full_count):
            n_cheap_cov += 1
        if est.oracle_covers(oracle_full_count):
            n_oracle_cov += 1
        if est.audit_report and est.audit_report.verdict is AuditVerdict.SAFE:
            n_safe += 1
            if est.covers(oracle_full_count):
                n_safe_and_cheap_cov += 1
            if est.oracle_covers(oracle_full_count):
                n_safe_and_oracle_cov += 1

    # 1. Cheap CI always covers cheap_full_count (Theorem 1).
    assert n_cheap_cov / n_trials >= 0.90

    # 2. Audit accepts most trials because per-call agreement is well
    #    above the threshold.
    assert n_safe / n_trials >= 0.5

    # 3. The cheap CI fails to cover oracle when audit accepts (the bug
    #    that motivates the bias correction).
    failure_rate = 1.0 - (n_safe_and_cheap_cov / max(1, n_safe))
    assert failure_rate >= 0.5, (
        f"cheap CI unexpectedly covers oracle in this setting "
        f"(rate={1 - failure_rate:.3f})"
    )

    # 4. The bias-corrected oracle CI restores coverage of the oracle
    #    truth when audit accepts.
    safe_oracle_cov = n_safe_and_oracle_cov / max(1, n_safe)
    assert safe_oracle_cov >= 0.85, (
        f"bias-corrected oracle CI coverage {safe_oracle_cov:.3f} below 0.85"
    )
