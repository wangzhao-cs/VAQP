"""Unit tests for the FEVER (D2) loader."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vaqp.data import (
    LabeledFilterWorkload,
    load_fever_filter,
    load_fever_groupby,
)
from vaqp.data.real_workload import labeled_label_fn


_FEVER_ROOT = Path(
    os.environ.get(
        "VAQP_FEVER_ROOT",
        "data/copenlu_fever_gold_evidence",
    )
)

_HAVE_FEVER = (
    _FEVER_ROOT.exists()
    and (_FEVER_ROOT / "valid.jsonl").exists()
)

pytestmark = pytest.mark.skipif(
    not _HAVE_FEVER,
    reason=f"FEVER dataset not present at {_FEVER_ROOT}; run `hf download "
    "copenlu/fever_gold_evidence --repo-type dataset --local-dir <root>`",
)


def test_load_fever_filter_basic():
    wl = load_fever_filter(n_documents=200, split="valid", seed=0)
    assert isinstance(wl, LabeledFilterWorkload)
    assert len(wl) == 200
    assert len(wl.documents) == len(wl.ground_truth_labels) == 200
    assert all(isinstance(d, str) and d for d in wl.documents)
    assert all(isinstance(b, bool) for b in wl.ground_truth_labels)
    assert 0 < wl.true_proportion < 1, "FEVER mixes verifiable & not-verifiable"
    assert "verifiable" in wl.predicate.lower()
    # Metadata round-trip carries the verdict for free downstream use.
    assert "verdict_per_doc" in wl.metadata
    assert len(wl.metadata["verdict_per_doc"]) == 200


def test_load_fever_filter_deterministic():
    a = load_fever_filter(n_documents=100, split="valid", seed=42)
    b = load_fever_filter(n_documents=100, split="valid", seed=42)
    assert a.documents == b.documents
    assert a.ground_truth_labels == b.ground_truth_labels


def test_load_fever_filter_seed_changes_sample():
    a = load_fever_filter(n_documents=100, split="valid", seed=0)
    b = load_fever_filter(n_documents=100, split="valid", seed=1)
    assert a.documents != b.documents


def test_labeled_label_fn_matches_truth():
    wl = load_fever_filter(n_documents=50, split="valid", seed=0)
    fn = labeled_label_fn(wl)
    for doc, lab in zip(wl.documents, wl.ground_truth_labels):
        assert fn(wl.predicate, doc) is lab


def test_load_fever_groupby_basic():
    wl = load_fever_groupby(n_documents=300, split="valid", seed=0)
    assert wl.classes == ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")
    assert len(wl.documents) == len(wl.true_class_per_doc) == 300
    # All three classes appear (with seed=0 on a 300-row sample this should hold).
    counts = wl.true_counts
    for c in wl.classes:
        assert c in counts
        assert counts[c] >= 1, f"class {c} missing from sample"
    assert sum(counts.values()) == 300
    assert "verdict" in wl.predicate.lower() or "supports" in wl.predicate.lower()


def test_groupby_no_space_label():
    """The original FEVER label has a space (NOT ENOUGH INFO); ours doesn't."""
    wl = load_fever_groupby(n_documents=100, split="valid", seed=0)
    assert "NOT_ENOUGH_INFO" in wl.classes
    assert "NOT ENOUGH INFO" not in wl.classes
    assert all(c in wl.classes for c in wl.true_class_per_doc)
