"""Unit tests for the four baselines (S4): Naive, SUPG, ABae, LOTUS."""

from __future__ import annotations

import numpy as np
import pytest

from vaqp.data import (
    make_review_workload,
    make_sentiment_workload,
    make_scored_workload,
    keyword_predicate_label_fn,
    sentiment_label_fn,
    true_score_fn,
)
from vaqp.llm import MockLLMClient

from vaqp.baselines.naive import naive_count, naive_groupby, naive_topk
from vaqp.baselines.supg import supg_count, supg_topk
from vaqp.baselines.abae import abae_count, abae_groupby
from vaqp.baselines.lotus import lotus_count, lotus_groupby, lotus_topk


# ============ Helpers ============

def _filter_llm(wl):
    return MockLLMClient(
        label_fn=keyword_predicate_label_fn(wl.keywords),
        score_fn=lambda _p, _d: 0.0,
    )

def _groupby_llm(wl):
    return MockLLMClient(
        label_fn=lambda _p, _d: False,
        classify_fn=sentiment_label_fn(wl),
        score_fn=lambda _p, _d: 0.0,
    )

def _topk_llm(wl):
    return MockLLMClient(
        label_fn=lambda _p, _d: False,
        score_fn=true_score_fn(wl),
    )


# ============ NAIVE ============

class TestNaive:
    def test_naive_count_returns_valid_ci(self):
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=0)
        llm = _filter_llm(wl)
        est = naive_count(
            population=wl.documents, predicate=wl.predicate, llm=llm,
            sample_size=100, confidence=0.95, rng=np.random.default_rng(1))
        assert est.ci[0] <= est.point <= est.ci[1]
        assert est.n_samples == 100
        assert est.ci[0] >= 0
        assert est.ci[1] <= 500

    def test_naive_count_coverage(self):
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=0)
        llm = _filter_llm(wl)
        truth = wl.true_count
        n_cov = sum(
            1 for t in range(200)
            if naive_count(
                population=wl.documents, predicate=wl.predicate, llm=llm,
                sample_size=100, confidence=0.95,
                rng=np.random.default_rng(t)
            ).covers(truth)
        )
        assert n_cov / 200 >= 0.90

    def test_naive_groupby_returns_all_classes(self):
        wl = make_sentiment_workload(n_documents=400, seed=0)
        llm = _groupby_llm(wl)
        est = naive_groupby(
            population=wl.documents, predicate=wl.predicate,
            classes=list(wl.classes), llm=llm,
            sample_size=80, confidence=0.95, rng=np.random.default_rng(2))
        assert set(est.counts.keys()) == set(wl.classes)
        for c in wl.classes:
            lo, hi = est.ci[c]
            assert lo <= est.counts[c] <= hi

    def test_naive_topk_returns_k_items(self):
        wl = make_scored_workload(n_documents=300, seed=0)
        llm = _topk_llm(wl)
        est = naive_topk(
            population=wl.documents, predicate=wl.predicate, k=10,
            llm=llm, sample_size=60, rng=np.random.default_rng(3))
        assert len(est.top_indices) == 10
        assert est.top_scores == sorted(est.top_scores, reverse=True)
        assert est.rank_ci[0] >= 1
        assert est.rank_ci[1] <= 300


# ============ SUPG ============

class TestSUPG:
    def test_supg_count_returns_valid_ci(self):
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=10)
        llm = _filter_llm(wl)
        # Use perfect proxy scores (= ground truth labels as float).
        label_fn = keyword_predicate_label_fn(wl.keywords)
        proxy = [1.0 if label_fn(wl.predicate, d) else 0.0
                 for d in wl.documents]
        est = supg_count(
            population=wl.documents, predicate=wl.predicate, llm=llm,
            proxy_scores=proxy, sample_size=100, confidence=0.95,
            rng=np.random.default_rng(11))
        assert est.ci[0] <= est.point <= est.ci[1]
        assert est.ci[0] >= 0

    def test_supg_count_coverage(self):
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=10)
        llm = _filter_llm(wl)
        label_fn = keyword_predicate_label_fn(wl.keywords)
        proxy = [1.0 if label_fn(wl.predicate, d) else 0.0
                 for d in wl.documents]
        truth = wl.true_count
        n_cov = sum(
            1 for t in range(200)
            if supg_count(
                population=wl.documents, predicate=wl.predicate, llm=llm,
                proxy_scores=proxy, sample_size=100, confidence=0.95,
                rng=np.random.default_rng(100 + t)
            ).covers(truth)
        )
        assert n_cov / 200 >= 0.90

    def test_supg_topk_returns_valid(self):
        wl = make_scored_workload(n_documents=300, seed=20)
        llm = _topk_llm(wl)
        proxy = list(wl.true_scores)
        est = supg_topk(
            population=wl.documents, predicate=wl.predicate, k=10,
            llm=llm, proxy_scores=proxy, sample_size=60,
            rng=np.random.default_rng(21))
        assert len(est.top_indices) <= 10
        assert est.rank_ci[0] >= 1


# ============ ABae ============

class TestABae:
    def test_abae_count_returns_valid_ci(self):
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=30)
        llm = _filter_llm(wl)
        est = abae_count(
            population=wl.documents, predicate=wl.predicate, llm=llm,
            sample_size=100, confidence=0.95, rng=np.random.default_rng(31))
        assert est.ci[0] <= est.point <= est.ci[1]
        assert est.ci[0] >= 0

    def test_abae_count_coverage(self):
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=30)
        llm = _filter_llm(wl)
        truth = wl.true_count
        n_cov = sum(
            1 for t in range(200)
            if abae_count(
                population=wl.documents, predicate=wl.predicate, llm=llm,
                sample_size=100, confidence=0.95,
                rng=np.random.default_rng(200 + t)
            ).covers(truth)
        )
        assert n_cov / 200 >= 0.88

    def test_abae_groupby_returns_all_classes(self):
        wl = make_sentiment_workload(n_documents=400, seed=40)
        llm = _groupby_llm(wl)
        est = abae_groupby(
            population=wl.documents, predicate=wl.predicate,
            classes=list(wl.classes), llm=llm,
            sample_size=80, confidence=0.95, rng=np.random.default_rng(41))
        assert set(est.counts.keys()) == set(wl.classes)
        for c in wl.classes:
            lo, hi = est.ci[c]
            assert lo <= hi


# ============ LOTUS ============

class TestLOTUS:
    def test_lotus_count_ci_is_degenerate(self):
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=50)
        llm = _filter_llm(wl)
        est = lotus_count(
            population=wl.documents, predicate=wl.predicate, llm=llm,
            sample_size=100, rng=np.random.default_rng(51))
        assert est.ci[0] == est.ci[1] == est.point

    def test_lotus_groupby_ci_is_degenerate(self):
        wl = make_sentiment_workload(n_documents=400, seed=60)
        llm = _groupby_llm(wl)
        est = lotus_groupby(
            population=wl.documents, predicate=wl.predicate,
            classes=list(wl.classes), llm=llm,
            sample_size=80, rng=np.random.default_rng(61))
        for c in wl.classes:
            assert est.ci[c][0] == est.ci[c][1]

    def test_lotus_topk_returns_items(self):
        wl = make_scored_workload(n_documents=300, seed=70)
        llm = _topk_llm(wl)
        est = lotus_topk(
            population=wl.documents, predicate=wl.predicate, k=10,
            llm=llm, sample_size=60, rng=np.random.default_rng(71))
        assert len(est.top_indices) == 10
        assert est.rank_ci[0] == est.rank_ci[1]  # degenerate

    def test_lotus_count_zero_coverage(self):
        """LOTUS has no CI so coverage should be poor."""
        wl = make_review_workload(n_documents=500, target_proportion=0.3, seed=50)
        llm = _filter_llm(wl)
        truth = wl.true_count
        n_cov = sum(
            1 for t in range(100)
            if lotus_count(
                population=wl.documents, predicate=wl.predicate, llm=llm,
                sample_size=100, rng=np.random.default_rng(300 + t)
            ).covers(truth)
        )
        # Point estimate rarely equals true count exactly.
        assert n_cov / 100 < 0.5
