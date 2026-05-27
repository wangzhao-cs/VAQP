"""Unit tests for the TREC-COVID (D3) loader."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vaqp.data import (
    ScoredWorkload,
    list_trec_covid_queries,
    load_trec_covid_topk,
)


_TREC_ROOT = Path(
    os.environ.get(
        "VAQP_TREC_COVID_ROOT",
        "data/beir_trec_covid",
    )
)
_QRELS_ROOT = Path(
    os.environ.get(
        "VAQP_TREC_COVID_QRELS_ROOT",
        "data/beir_trec_covid_qrels",
    )
)
_HAVE_TREC = (
    _TREC_ROOT.exists()
    and (_TREC_ROOT / "corpus" / "corpus-00000-of-00001.parquet").exists()
    and _QRELS_ROOT.exists()
    and (_QRELS_ROOT / "test.tsv").exists()
)

pytestmark = pytest.mark.skipif(
    not _HAVE_TREC,
    reason="TREC-COVID corpus / qrels not present locally",
)


def test_list_queries_has_50():
    qs = list_trec_covid_queries()
    assert len(qs) == 50, f"expected 50 BEIR TREC-COVID queries, got {len(qs)}"
    qid, qtext, n_judged, n_relevant = qs[0]
    assert qid == "1"
    assert "covid" in qtext.lower()
    assert n_judged > 100
    assert 0 < n_relevant < n_judged


def test_load_topk_query1():
    wl = load_trec_covid_topk(query_id="1")
    assert isinstance(wl, ScoredWorkload)
    # Most TREC-COVID queries have ~1300 judged docs.
    assert 500 < len(wl) < 3000, f"unexpected workload size {len(wl)}"
    assert len(wl.documents) == len(wl.true_scores)
    assert all(isinstance(d, str) and d for d in wl.documents)
    assert all(s in (0.0, 1.0, 2.0) for s in wl.true_scores), (
        "TREC-COVID relevance grades are 0/1/2"
    )
    # Predicate should embed the original query text.
    assert "origin of COVID-19".lower() in wl.predicate.lower()


def test_load_topk_top_k_indices_consistent():
    wl = load_trec_covid_topk(query_id="1")
    top10 = wl.top_k_indices(10)
    assert len(top10) == 10
    # The top-10 indices should all have score >= the 10th-best.
    cutoff = sorted(wl.true_scores, reverse=True)[9]
    for i in top10:
        assert wl.true_scores[i] >= cutoff


def test_unknown_query_id_raises():
    with pytest.raises(KeyError):
        load_trec_covid_topk(query_id="9999")
