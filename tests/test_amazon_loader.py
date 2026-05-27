"""Unit tests for the Amazon Reviews (D1) loader."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vaqp.data import (
    CategoricalWorkload,
    LabeledFilterWorkload,
    ScoredWorkload,
    load_amazon_filter,
    load_amazon_groupby,
    load_amazon_topk,
)


_AMAZON_ROOT = Path(
    os.environ.get(
        "VAQP_AMAZON_ROOT",
        "data/amazon_reviews_2023",
    )
)
_HAVE_AMAZON = (
    _AMAZON_ROOT.exists()
    and (_AMAZON_ROOT / "raw" / "review_categories" / "Subscription_Boxes.jsonl").exists()
)

pytestmark = pytest.mark.skipif(
    not _HAVE_AMAZON,
    reason=f"Amazon Reviews not present at {_AMAZON_ROOT}",
)


def test_load_filter_basic():
    wl = load_amazon_filter(n_documents=200, seed=0)
    assert isinstance(wl, LabeledFilterWorkload)
    assert len(wl) == 200
    assert len(wl.documents) == len(wl.ground_truth_labels) == 200
    assert all(isinstance(d, str) and len(d) >= 20 for d in wl.documents)
    assert 0 < wl.true_proportion < 1
    assert "defect" in wl.predicate.lower() or "quality" in wl.predicate.lower()


def test_load_filter_deterministic():
    a = load_amazon_filter(n_documents=100, seed=42)
    b = load_amazon_filter(n_documents=100, seed=42)
    assert a.documents == b.documents
    assert a.ground_truth_labels == b.ground_truth_labels


def test_load_groupby_basic():
    wl = load_amazon_groupby(n_documents=300, seed=0)
    assert isinstance(wl, CategoricalWorkload)
    assert wl.classes == ("positive", "negative", "neutral")
    assert len(wl.documents) == len(wl.true_class_per_doc) == 300
    assert sum(wl.true_counts.values()) == 300
    for c in wl.classes:
        assert c in wl.true_counts
    assert all(c in wl.classes for c in wl.true_class_per_doc)


def test_load_topk_basic():
    wl = load_amazon_topk(n_documents=300, seed=0)
    assert isinstance(wl, ScoredWorkload)
    assert len(wl) == 300
    assert len(wl.documents) == len(wl.true_scores) == 300
    assert all(0.0 <= s <= 1.0 for s in wl.true_scores)
    top10 = wl.top_k_indices(10)
    assert len(top10) == 10
    cutoff = sorted(wl.true_scores, reverse=True)[9]
    for i in top10:
        assert wl.true_scores[i] >= cutoff


def test_load_topk_helpful_votes_spread():
    """There should be some non-zero helpful votes in 1000 reviews."""
    wl = load_amazon_topk(n_documents=1000, seed=0)
    n_nonzero = sum(1 for s in wl.true_scores if s > 0)
    assert n_nonzero >= 10, f"only {n_nonzero} non-zero scores in 1000 reviews"
