"""Yelp Review Full workload loader — D4.

Source: ``Yelp/yelp_review_full`` (50K test, 650K train). Each review has::

    label (0–4 → 1–5 stars), text

We expose two loaders:

* :func:`load_yelp_filter` — SEM_FILTER: "Does this review describe a
  negative experience?" Ground truth: ``label <= 1`` (1–2 stars).
* :func:`load_yelp_groupby` — SEM_GROUPBY: 3-class sentiment derived
  from ``label ∈ {3-4 → positive, 0-1 → negative, 2 → neutral}``.
"""

from __future__ import annotations

import random
from typing import Optional, Tuple

from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.data.workload import CategoricalWorkload


_FILTER_PREDICATE = (
    "Does this review describe a negative experience where the reviewer "
    "is clearly dissatisfied with the service or product? "
    "Answer YES or NO."
)
_GROUPBY_PREDICATE = (
    "Classify the overall sentiment of this review into one of three "
    "classes: positive (satisfied), negative (dissatisfied), or neutral "
    "(mixed or indifferent feelings)."
)


def _load_raw(n_documents: int, seed: int, split: str = "test"):
    """Load and sample Yelp reviews via HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset("Yelp/yelp_review_full", split=split)
    items = list(ds)
    rng = random.Random(seed)
    rng.shuffle(items)
    # Filter very short reviews
    items = [r for r in items if len(r["text"].strip()) >= 30]
    if 0 < n_documents < len(items):
        items = items[:n_documents]
    return items


def _label_to_sentiment(label: int) -> str:
    """Map 0-4 label to 3-class sentiment."""
    if label >= 3:     # 4-5 stars
        return "positive"
    elif label <= 1:   # 1-2 stars
        return "negative"
    return "neutral"   # 3 stars


def load_yelp_filter(
    n_documents: int = 2000,
    *,
    seed: int = 0,
    split: str = "test",
) -> LabeledFilterWorkload:
    """Load Yelp as a SEM_FILTER workload.

    Ground truth: ``label <= 1`` (1–2 stars → negative experience).
    """
    items = _load_raw(n_documents, seed, split)
    documents = [r["text"].strip() for r in items]
    labels = [r["label"] <= 1 for r in items]
    return LabeledFilterWorkload(
        name=f"yelp_negative_n{len(documents)}",
        documents=documents,
        predicate=_FILTER_PREDICATE,
        ground_truth_labels=labels,
        metadata={"source": "Yelp/yelp_review_full", "split": split},
    )


def load_yelp_groupby(
    n_documents: int = 2000,
    *,
    seed: int = 0,
    split: str = "test",
) -> CategoricalWorkload:
    """Load Yelp as a 3-class SEM_GROUPBY workload.

    Ground truth: ``{4-5 → positive, 1-2 → negative, 3 → neutral}``.
    """
    items = _load_raw(n_documents, seed, split)
    documents = [r["text"].strip() for r in items]
    classes: Tuple[str, ...] = ("positive", "negative", "neutral")
    true_class = [_label_to_sentiment(r["label"]) for r in items]
    counts = {c: sum(1 for x in true_class if x == c) for c in classes}
    return CategoricalWorkload(
        documents=documents,
        predicate=_GROUPBY_PREDICATE,
        classes=classes,
        true_class_per_doc=true_class,
        true_counts=counts,
    )
