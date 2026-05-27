"""Unit tests for ``vaqp.estimators.vaqp_count_multi`` (M4 shared sampling)."""

from __future__ import annotations

import numpy as np
import pytest

from vaqp.data import keyword_predicate_label_fn, make_review_workload
from vaqp.estimators import BoundMethod, vaqp_count_multi
from vaqp.llm import MockLLMClient


def _multi_predicate_llm(predicate_to_label_fn):
    """Build a MockLLMClient that dispatches on the predicate string."""

    def _label_fn(predicate: str, document: str) -> bool:
        return bool(predicate_to_label_fn[predicate](predicate, document))

    return MockLLMClient(label_fn=_label_fn)


def _shared_population(seed: int = 0):
    """Build a single workload with three correlated keyword sets."""
    rng = np.random.default_rng(seed)
    n = 800
    docs = []
    truths = {"P1": [], "P2": [], "P3": []}
    for i in range(n):
        flags = rng.random(3)
        s1 = "billing dispute" if flags[0] < 0.40 else ""
        s2 = "delivery delay" if flags[1] < 0.30 else ""
        s3 = "refund request" if flags[2] < 0.25 else ""
        text = f"{s1} {s2} {s3} customer note id={i}".strip()
        docs.append(text)
        truths["P1"].append("billing dispute" in text)
        truths["P2"].append("delivery delay" in text)
        truths["P3"].append("refund request" in text)

    predicate_to_label_fn = {
        "billing dispute": keyword_predicate_label_fn(("billing dispute",)),
        "delivery delay": keyword_predicate_label_fn(("delivery delay",)),
        "refund request": keyword_predicate_label_fn(("refund request",)),
    }
    predicates = {
        "P1": "billing dispute",
        "P2": "delivery delay",
        "P3": "refund request",
    }
    true_counts = {name: int(sum(truths[name])) for name in predicates}
    return docs, predicates, predicate_to_label_fn, true_counts


def test_multi_returns_one_estimate_per_predicate():
    docs, predicates, label_fns, _ = _shared_population(seed=0)
    llm = _multi_predicate_llm(label_fns)
    est = vaqp_count_multi(
        population=docs,
        predicates=predicates,
        llm=llm,
        sample_size=150,
        rng=np.random.default_rng(1),
    )
    assert set(est.per_predicate.keys()) == set(predicates.keys())
    for name, sub in est.per_predicate.items():
        assert sub.n_samples == 150
        assert sub.n_population == len(docs)
        # Bonferroni-corrected per-predicate confidence.
        m = len(predicates)
        expected = 1.0 - (1.0 - est.joint_confidence) / m
        assert sub.confidence == pytest.approx(expected)


def test_multi_rejects_invalid_inputs():
    docs, _, label_fns, _ = _shared_population(seed=1)
    llm = _multi_predicate_llm(label_fns)
    with pytest.raises(ValueError):
        vaqp_count_multi(
            population=docs,
            predicates={},
            llm=llm,
            sample_size=10,
        )
    with pytest.raises(ValueError):
        vaqp_count_multi(
            population=docs,
            predicates={"x": "y"},
            llm=llm,
            sample_size=0,
        )


def test_multi_joint_coverage_meets_target():
    """Empirical joint coverage must meet the nominal level via Bonferroni."""
    docs, predicates, label_fns, true_counts = _shared_population(seed=2)
    llm = _multi_predicate_llm(label_fns)
    confidence = 0.95
    n_trials = 300
    n_joint = 0
    for trial in range(n_trials):
        est = vaqp_count_multi(
            population=docs,
            predicates=predicates,
            llm=llm,
            sample_size=200,
            confidence=confidence,
            bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
            rng=np.random.default_rng(1000 + trial),
        )
        if est.covers(true_counts):
            n_joint += 1
    coverage = n_joint / n_trials
    assert coverage >= 0.92, f"joint coverage {coverage:.3f} < 0.92"


def test_multi_conjunction_ci_covers_truth():
    """The conjunction CI is a valid CI for the AND-of-all-predicates count."""
    docs, predicates, label_fns, _ = _shared_population(seed=3)
    llm = _multi_predicate_llm(label_fns)
    # Compute true conjunction count.
    fns = [label_fns[predicates[name]] for name in predicates]
    true_conj = sum(
        1 for d in docs if all(fn("", d) for fn in fns)
    )
    confidence = 0.95
    n_trials = 200
    n_cov = 0
    for trial in range(n_trials):
        est = vaqp_count_multi(
            population=docs,
            predicates=predicates,
            llm=llm,
            sample_size=300,
            confidence=confidence,
            rng=np.random.default_rng(2000 + trial),
        )
        low, high = est.conjunction_ci
        if low <= true_conj <= high:
            n_cov += 1
    coverage = n_cov / n_trials
    # Bonferroni-allocated alpha/m to the conjunction is conservative.
    assert coverage >= 0.95, f"conjunction CI coverage {coverage:.3f} < 0.95"
