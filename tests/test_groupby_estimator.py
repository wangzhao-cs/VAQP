"""Unit tests for ``vaqp.estimators.vaqp_groupby`` (M2)."""

from __future__ import annotations

import numpy as np
import pytest

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import (
    make_sentiment_workload,
    sentiment_label_fn,
)
from vaqp.estimators import BoundMethod, vaqp_groupby
from vaqp.llm import MockLLMClient


def _build(workload):
    return MockLLMClient(
        label_fn=lambda _p, _d: False,  # filter unused for groupby
        classify_fn=sentiment_label_fn(workload),
    )


# ---------------------------------------------------------------------------
# Smoke + invariants
# ---------------------------------------------------------------------------


def test_groupby_returns_one_ci_per_class():
    wl = make_sentiment_workload(n_documents=500, seed=0)
    llm = _build(wl)
    est = vaqp_groupby(
        population=wl.documents,
        predicate=wl.predicate,
        classes=wl.classes,
        llm=llm,
        sample_size=100,
        rng=np.random.default_rng(1),
    )
    assert set(est.counts.keys()) == set(wl.classes)
    assert set(est.ci.keys()) == set(wl.classes)
    for cls in wl.classes:
        low, high = est.ci[cls]
        assert 0.0 <= low <= high <= len(wl)
    # Counts sum to roughly N (multinomial property).
    assert abs(sum(est.counts.values()) - len(wl)) < 1.0


def test_groupby_rejects_invalid_inputs():
    wl = make_sentiment_workload(n_documents=200, seed=2)
    llm = _build(wl)
    with pytest.raises(ValueError):
        vaqp_groupby(
            population=wl.documents,
            predicate=wl.predicate,
            classes=(),  # empty
            llm=llm,
            sample_size=10,
        )
    with pytest.raises(ValueError):
        vaqp_groupby(
            population=wl.documents,
            predicate=wl.predicate,
            classes=("a", "a", "b"),  # duplicates
            llm=llm,
            sample_size=10,
        )


# ---------------------------------------------------------------------------
# Joint coverage of true class counts (Bonferroni multinomial)
# ---------------------------------------------------------------------------


def test_groupby_simultaneous_coverage_meets_target():
    """Joint coverage of all class counts must meet the nominal level."""
    wl = make_sentiment_workload(n_documents=1000, seed=10)
    llm = _build(wl)
    confidence = 0.95
    n_trials = 300
    n_covered_jointly = 0
    for trial in range(n_trials):
        est = vaqp_groupby(
            population=wl.documents,
            predicate=wl.predicate,
            classes=wl.classes,
            llm=llm,
            sample_size=200,
            confidence=confidence,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=np.random.default_rng(1000 + trial),
        )
        if est.covers(wl.true_counts):
            n_covered_jointly += 1
    coverage = n_covered_jointly / n_trials
    # Bonferroni is conservative; observed coverage should beat the
    # target. We use a 0.92 floor to allow for trial-level noise.
    assert coverage >= 0.92, f"joint coverage {coverage:.3f} < 0.92"


def test_groupby_per_class_coverage_meets_per_class_target():
    """Each per-class CI separately covers its class with high probability."""
    wl = make_sentiment_workload(n_documents=1000, seed=11)
    llm = _build(wl)
    confidence = 0.95
    n_trials = 300
    per_class_hits = {c: 0 for c in wl.classes}
    for trial in range(n_trials):
        est = vaqp_groupby(
            population=wl.documents,
            predicate=wl.predicate,
            classes=wl.classes,
            llm=llm,
            sample_size=200,
            confidence=confidence,
            rng=np.random.default_rng(2000 + trial),
        )
        for cls in wl.classes:
            low, high = est.ci[cls]
            if low <= wl.true_counts[cls] <= high:
                per_class_hits[cls] += 1
    for cls, hits in per_class_hits.items():
        rate = hits / n_trials
        # Bonferroni gives 1 - alpha/K per class >= 0.9875 for K=4 at
        # confidence=0.95; we use 0.95 as a coarse acceptance floor.
        assert rate >= 0.95, f"class {cls!r} per-class coverage {rate:.3f} < 0.95"


# ---------------------------------------------------------------------------
# Audit + bias-corrected oracle CIs (parallel of count.py §C3)
# ---------------------------------------------------------------------------


def test_groupby_oracle_ci_present_when_audit_runs():
    wl = make_sentiment_workload(n_documents=500, seed=20)
    cheap = _build(wl)
    oracle = _build(wl)
    cfg = AuditConfig(audit_fraction=0.3, min_agreement_lower=0.85)

    est = vaqp_groupby(
        population=wl.documents,
        predicate=wl.predicate,
        classes=wl.classes,
        llm=cheap,
        sample_size=200,
        rng=np.random.default_rng(21),
        oracle=oracle,
        audit_config=cfg,
    )
    assert est.audit_report is not None
    assert est.audit_report.verdict is AuditVerdict.SAFE  # cheap == oracle
    assert est.oracle_ci is not None
    assert set(est.oracle_ci.keys()) == set(wl.classes)
    for cls in wl.classes:
        cheap_low, cheap_high = est.ci[cls]
        oracle_low, oracle_high = est.oracle_ci[cls]
        assert oracle_low <= cheap_low
        assert oracle_high >= cheap_high
    assert est.oracle_confidence is not None
    assert est.oracle_confidence == pytest.approx(0.95 - cfg.audit_alpha)


def test_groupby_audit_unsafe_when_classes_disagree():
    """If cheap and oracle disagree on most documents, audit must reject."""
    wl = make_sentiment_workload(n_documents=500, seed=22)
    cheap = _build(wl)
    # Oracle deliberately permutes the class labels so per-call agreement
    # collapses to ~0.
    permuted = list(wl.classes[1:]) + [wl.classes[0]]
    perm_map = dict(zip(wl.classes, permuted))

    def perm_classify(_p, document, classes):
        true_cls = sentiment_label_fn(wl)(_p, document, classes)
        return perm_map[true_cls]

    oracle = MockLLMClient(label_fn=lambda _p, _d: False, classify_fn=perm_classify)
    cfg = AuditConfig(audit_fraction=0.3, min_agreement_lower=0.85)

    est = vaqp_groupby(
        population=wl.documents,
        predicate=wl.predicate,
        classes=wl.classes,
        llm=cheap,
        sample_size=200,
        rng=np.random.default_rng(23),
        oracle=oracle,
        audit_config=cfg,
    )
    assert est.audit_report is not None
    assert est.audit_report.verdict is AuditVerdict.UNSAFE
