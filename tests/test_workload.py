"""Tests for the synthetic workload generator."""

from __future__ import annotations

from vaqp.data import keyword_predicate_label_fn, make_review_workload


def test_workload_has_correct_truth():
    wl = make_review_workload(n_documents=1000, target_proportion=0.25, seed=42)
    label_fn = keyword_predicate_label_fn(wl.keywords)
    truth_recomputed = sum(1 for d in wl.documents if label_fn(wl.predicate, d))
    assert truth_recomputed == wl.true_count
    assert wl.true_count == 250  # exact for 0.25 * 1000


def test_workload_is_deterministic_for_same_seed():
    a = make_review_workload(n_documents=500, target_proportion=0.3, seed=7)
    b = make_review_workload(n_documents=500, target_proportion=0.3, seed=7)
    assert a.documents == b.documents
    assert a.true_count == b.true_count


def test_extreme_proportions_safe():
    rare = make_review_workload(n_documents=1000, target_proportion=0.01, seed=0)
    common = make_review_workload(n_documents=1000, target_proportion=0.99, seed=0)
    assert rare.true_count == 10
    assert common.true_count == 990
