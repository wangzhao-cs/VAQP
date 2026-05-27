"""Amazon Reviews 2023 workload loader — D1.

Source: ``McAuley-Lab/Amazon-Reviews-2023`` (Subscription_Boxes subset,
16,216 reviews). Each review has::

    rating (1–5), title, text, helpful_vote, verified_purchase, ...

We expose three loaders matching the three SEM operator tracks:

* :func:`load_amazon_filter` — SEM_FILTER: "Does this review describe
  a product defect or quality issue?" Ground truth requires GPT-4o
  labeling (see ``oracle_label_path``). Falls back to
  ``rating <= 2`` as a metadata proxy when no oracle labels are
  available.
* :func:`load_amazon_groupby` — SEM_GROUPBY on sentiment: classes
  ``("positive", "negative", "neutral")`` derived from
  ``rating ∈ {4-5, 1-2, 3}``.
* :func:`load_amazon_topk` — SEM_TOPK on review helpfulness / detail:
  ground-truth score = ``min(helpful_vote, 50) / 50`` (capped &
  normalized).

All loaders sample ``n_documents`` rows with a fixed seed.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.data.workload import CategoricalWorkload, ScoredWorkload


_DEFAULT_ROOT = Path(
    os.environ.get(
        "VAQP_AMAZON_ROOT",
        "data/amazon_reviews_2023",
    )
)
_DEFAULT_CATEGORY = "Subscription_Boxes"

_FILTER_PREDICATE = (
    "Does this product review describe a product defect, quality issue, "
    "or complaint about the product not working as expected? "
    "Answer YES or NO."
)
_GROUPBY_PREDICATE = (
    "Classify the overall sentiment of this product review into one of "
    "three classes: positive (the reviewer is satisfied), negative (the "
    "reviewer is dissatisfied), or neutral (mixed or indifferent feelings)."
)
_TOPK_PREDICATE = (
    "Rate how helpful and detailed this product review is on a scale "
    "from 0 to 1, where 1 means extremely helpful with specific details "
    "and 0 means unhelpful or empty."
)

_HELPFUL_VOTE_CAP = 50.0


def _read_reviews(
    root: Path,
    category: str,
    n_documents: int,
    seed: int,
    min_text_length: int = 20,
) -> List[dict]:
    """Read and sample reviews from a category jsonl file."""
    path = root / "raw" / "review_categories" / f"{category}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Amazon Reviews file not found at {path}. "
            f"Download with: hf download McAuley-Lab/Amazon-Reviews-2023 "
            f"raw/review_categories/{category}.jsonl "
            f"--repo-type dataset --local-dir <root>"
        )
    rows: List[dict] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            text = (r.get("text") or "").strip()
            if len(text) < min_text_length:
                continue
            rows.append(r)
    rng = random.Random(seed)
    rng.shuffle(rows)
    if n_documents <= 0 or n_documents > len(rows):
        return rows
    return rows[:n_documents]


def _review_text(r: dict) -> str:
    """Combine title + text into a single document string."""
    title = (r.get("title") or "").strip()
    text = (r.get("text") or "").strip()
    if title:
        return f"{title}. {text}"
    return text


def _rating_to_sentiment(rating: float) -> str:
    if rating >= 4.0:
        return "positive"
    elif rating <= 2.0:
        return "negative"
    return "neutral"


def load_amazon_filter(
    n_documents: int = 2000,
    *,
    category: str = _DEFAULT_CATEGORY,
    seed: int = 0,
    root: Optional[Path] = None,
    oracle_label_path: Optional[Path] = None,
) -> LabeledFilterWorkload:
    """Load Amazon Reviews as a SEM_FILTER workload.

    Parameters
    ----------
    oracle_label_path
        Optional path to a jsonl file with GPT-4o oracle labels.
        Each line: ``{"text": "...", "label": true/false}``.
        If ``None``, falls back to metadata proxy: ``rating <= 2``.
    """
    root = Path(root) if root is not None else _DEFAULT_ROOT
    rows = _read_reviews(root, category, n_documents, seed)

    documents = [_review_text(r) for r in rows]

    if oracle_label_path is not None and Path(oracle_label_path).exists():
        # Load GPT-4o oracle labels.
        oracle_map: Dict[str, bool] = {}
        with Path(oracle_label_path).open() as fh:
            for line in fh:
                entry = json.loads(line.strip())
                oracle_map[entry["text"]] = bool(entry["label"])
        labels = [oracle_map.get(doc, False) for doc in documents]
    else:
        # Metadata proxy: rating <= 2 ≈ "complains about defect".
        labels = [r["rating"] <= 2.0 for r in rows]

    return LabeledFilterWorkload(
        name=f"amazon_{category}_filter_n{len(documents)}",
        documents=documents,
        predicate=_FILTER_PREDICATE,
        ground_truth_labels=labels,
        metadata={
            "source": f"McAuley-Lab/Amazon-Reviews-2023/{category}",
            "oracle_label_path": str(oracle_label_path) if oracle_label_path else "metadata_proxy",
            "ratings": [r["rating"] for r in rows],
        },
    )


def load_amazon_groupby(
    n_documents: int = 2000,
    *,
    category: str = _DEFAULT_CATEGORY,
    seed: int = 0,
    root: Optional[Path] = None,
) -> CategoricalWorkload:
    """Load Amazon Reviews as a 3-class SEM_GROUPBY workload on sentiment.

    Ground truth: ``rating ∈ {4-5} → positive``, ``{1-2} → negative``,
    ``{3} → neutral``.
    """
    root = Path(root) if root is not None else _DEFAULT_ROOT
    rows = _read_reviews(root, category, n_documents, seed)
    documents = [_review_text(r) for r in rows]
    classes: Tuple[str, ...] = ("positive", "negative", "neutral")
    true_class = [_rating_to_sentiment(r["rating"]) for r in rows]
    counts = {c: sum(1 for x in true_class if x == c) for c in classes}
    return CategoricalWorkload(
        documents=documents,
        predicate=_GROUPBY_PREDICATE,
        classes=classes,
        true_class_per_doc=true_class,
        true_counts=counts,
    )


def load_amazon_topk(
    n_documents: int = 2000,
    *,
    category: str = _DEFAULT_CATEGORY,
    seed: int = 0,
    root: Optional[Path] = None,
) -> ScoredWorkload:
    """Load Amazon Reviews as a SEM_TOPK workload on helpfulness.

    Ground-truth score: ``min(helpful_vote, 50) / 50`` — capped at 50
    and normalized to [0, 1]. This gives a meaningful spread with
    natural ties at 0 (majority of reviews).
    """
    root = Path(root) if root is not None else _DEFAULT_ROOT
    rows = _read_reviews(root, category, n_documents, seed)
    documents = [_review_text(r) for r in rows]
    scores = [
        min(float(r.get("helpful_vote", 0)), _HELPFUL_VOTE_CAP) / _HELPFUL_VOTE_CAP
        for r in rows
    ]
    return ScoredWorkload(
        documents=documents,
        predicate=_TOPK_PREDICATE,
        true_scores=scores,
    )
