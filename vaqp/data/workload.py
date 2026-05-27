"""Synthetic workload + ground-truth labelling for M1 coverage experiments.

We need a setting where:
1. Documents look superficially like real reviews / reports.
2. The "LLM" is a deterministic rule the experiment can audit.
3. We control the true selectivity ``p`` so we can stress every regime
   (very small ``p``, balanced, very large ``p``).

The workload is a list of strings drawn from a fixed bag of templates
plus optional "trigger" keywords; the ground-truth predicate label is
``True`` iff *any* keyword from the predicate's keyword set occurs in the
document. This is a deterministic, side-effect-free oracle against which
the coverage experiments compute exact ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


_TEMPLATES: Tuple[str, ...] = (
    "Customer reports {keyword} and asks for resolution.",
    "The product was fine but the {keyword} was disappointing.",
    "Service representative ignored my complaint about {keyword}.",
    "Despite the issue with {keyword}, support was responsive.",
    "Filed a request because of {keyword} concerns.",
    "Routine purchase, nothing to do with {keyword}.",
    "Long phone call discussing {keyword} in detail.",
    "Refund requested due to {keyword} problems.",
)

_NEUTRAL_FILLERS: Tuple[str, ...] = (
    "the experience was as expected.",
    "I have no further feedback to provide.",
    "Delivery was on time and packaging acceptable.",
    "Will continue to use this service.",
    "Pricing seemed reasonable for the category.",
    "No notable observations beyond this.",
)


@dataclass(frozen=True)
class SyntheticWorkload:
    """A synthetic ``(documents, predicate, ground_truth_count)`` workload.

    Attributes
    ----------
    documents
        The full population.
    predicate
        Natural-language predicate string passed to the LLM.
    keywords
        Set of trigger keywords; an oracle returns True iff any keyword
        occurs in the document.
    true_count
        Exact number of documents in ``documents`` that satisfy the
        keyword rule. Computed once at construction time.
    true_proportion
        ``true_count / len(documents)``.
    """

    documents: List[str]
    predicate: str
    keywords: Tuple[str, ...]
    true_count: int
    true_proportion: float

    def __len__(self) -> int:
        return len(self.documents)


def keyword_predicate_label_fn(
    keywords: Sequence[str],
) -> Callable[[str, str], bool]:
    """Build a ``label_fn`` for use with ``MockLLMClient``.

    The returned function returns ``True`` iff *any* of ``keywords``
    occurs (case-insensitively) in the document. It ignores its first
    argument (``predicate``) — the predicate is only carried through for
    realism, the rule is parameterized by ``keywords``.
    """
    lowered = tuple(k.lower() for k in keywords)

    def _label_fn(_predicate: str, document: str) -> bool:
        doc = document.lower()
        return any(k in doc for k in lowered)

    return _label_fn


def _generate_document(
    rng: np.random.Generator,
    keywords: Sequence[str],
    is_positive: bool,
) -> str:
    """Generate one synthetic review."""
    if is_positive:
        kw = str(rng.choice(keywords))
        template = str(rng.choice(_TEMPLATES))
        body = template.format(keyword=kw)
    else:
        # Use a placeholder that is *not* one of the keywords.
        decoys = ("delivery", "packaging", "discount", "color", "size", "shipping")
        kw = str(rng.choice(decoys))
        template = str(rng.choice(_TEMPLATES))
        body = template.format(keyword=kw)

    filler = str(rng.choice(_NEUTRAL_FILLERS))
    return f"{body} {filler}"


def make_review_workload(
    n_documents: int = 5000,
    target_proportion: float = 0.2,
    keywords: Sequence[str] = ("billing dispute", "unfair charge", "incorrect bill"),
    predicate: str = "the customer complains about a billing dispute",
    seed: int = 0,
) -> SyntheticWorkload:
    """Construct a deterministic synthetic review workload.

    Parameters
    ----------
    n_documents
        Total population size.
    target_proportion
        Approximate fraction of documents that should satisfy the
        predicate (the realised proportion is exact up to integer rounding).
    keywords
        Trigger phrases that mark a document as positive.
    predicate
        Natural-language predicate string carried through for realism.
    seed
        Reproducibility seed.

    Returns
    -------
    SyntheticWorkload
        Including the exact ``true_count`` computed by full-population
        evaluation of the keyword rule.
    """
    if n_documents <= 0:
        raise ValueError("n_documents must be positive")
    if not 0.0 <= target_proportion <= 1.0:
        raise ValueError("target_proportion must be in [0, 1]")
    if len(keywords) == 0:
        raise ValueError("keywords must be non-empty")

    rng = np.random.default_rng(seed)

    n_positive = int(round(target_proportion * n_documents))
    n_negative = n_documents - n_positive
    is_positive_flags: List[int] = [1] * n_positive + [0] * n_negative
    rng.shuffle(is_positive_flags)

    documents: List[str] = [
        _generate_document(rng, keywords, bool(flag)) for flag in is_positive_flags
    ]

    label_fn = keyword_predicate_label_fn(keywords)
    true_count = sum(1 for d in documents if label_fn(predicate, d))
    true_proportion = true_count / n_documents

    return SyntheticWorkload(
        documents=documents,
        predicate=predicate,
        keywords=tuple(keywords),
        true_count=true_count,
        true_proportion=true_proportion,
    )


# ---------------------------------------------------------------------------
# Categorical (SEM_GROUPBY) workloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CategoricalWorkload:
    """Synthetic workload for SEM_GROUPBY with a fixed class set."""

    documents: List[str]
    predicate: str
    classes: Tuple[str, ...]
    true_class_per_doc: List[str]
    true_counts: Dict[str, int]

    def __len__(self) -> int:
        return len(self.documents)


_CATEGORICAL_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "positive": (
        "Loved the {kw}, would buy again.",
        "Happy customer, the {kw} exceeded expectations.",
        "Outstanding {kw} and great service overall.",
    ),
    "negative": (
        "The {kw} was awful, will not return.",
        "Very unhappy with the {kw}, refund please.",
        "Disappointing {kw} and terrible support.",
    ),
    "neutral": (
        "The {kw} was okay, nothing remarkable.",
        "Average experience with the {kw}.",
        "Neutral opinion about the {kw} feature.",
    ),
    "mixed": (
        "Liked the {kw} but the rest fell short.",
        "Some good points about the {kw}, others not so much.",
        "Mixed feelings, the {kw} works some of the time.",
    ),
}

_CATEGORICAL_KEYWORDS: Tuple[str, ...] = (
    "delivery",
    "packaging",
    "battery",
    "screen",
    "support",
    "price",
)


def make_sentiment_workload(
    n_documents: int = 1000,
    target_distribution: Optional[Dict[str, float]] = None,
    seed: int = 0,
) -> CategoricalWorkload:
    """Build a categorical workload with four sentiment classes.

    The default distribution is intentionally non-uniform
    (positive=0.45, negative=0.30, neutral=0.15, mixed=0.10) so the
    Bonferroni-multinomial CIs are stressed across rare and common
    classes simultaneously.
    """
    if target_distribution is None:
        target_distribution = {
            "positive": 0.45,
            "negative": 0.30,
            "neutral": 0.15,
            "mixed": 0.10,
        }

    classes = tuple(target_distribution.keys())
    if not all(c in _CATEGORICAL_TEMPLATES for c in classes):
        raise ValueError(
            f"each class must have templates; missing for "
            f"{set(classes) - set(_CATEGORICAL_TEMPLATES)}"
        )

    probs = np.array([target_distribution[c] for c in classes], dtype=float)
    if not np.isclose(probs.sum(), 1.0, atol=1e-6):
        raise ValueError("target_distribution must sum to 1")

    rng = np.random.default_rng(seed)
    counts = np.zeros(len(classes), dtype=int)
    target_counts = np.round(probs * n_documents).astype(int)
    # Force the rounded counts to sum to ``n_documents``.
    diff = n_documents - int(target_counts.sum())
    if diff != 0:
        adj_idx = int(np.argmax(target_counts))
        target_counts[adj_idx] += diff

    classes_per_doc: List[str] = []
    for cls, n in zip(classes, target_counts):
        classes_per_doc.extend([cls] * int(n))
    rng.shuffle(classes_per_doc)
    counts_dict = {c: int(n) for c, n in zip(classes, target_counts)}

    documents: List[str] = []
    for cls in classes_per_doc:
        template = str(rng.choice(_CATEGORICAL_TEMPLATES[cls]))
        kw = str(rng.choice(_CATEGORICAL_KEYWORDS))
        body = template.format(kw=kw)
        filler = str(rng.choice(_NEUTRAL_FILLERS))
        documents.append(f"{body} {filler}")

    return CategoricalWorkload(
        documents=documents,
        predicate="classify the customer sentiment about this review",
        classes=classes,
        true_class_per_doc=classes_per_doc,
        true_counts=counts_dict,
    )


def sentiment_label_fn(
    workload: CategoricalWorkload,
) -> Callable[[str, str, Sequence[str]], str]:
    """Build a deterministic ``classify_fn`` for ``MockLLMClient`` from a
    :class:`CategoricalWorkload`.

    Returned function looks up the document's true class via the workload
    instead of re-deriving it from the text, which would couple the test
    to template wording.
    """
    doc_to_class = {
        doc: cls
        for doc, cls in zip(workload.documents, workload.true_class_per_doc)
    }

    def _fn(_predicate: str, document: str, classes: Sequence[str]) -> str:
        cls = doc_to_class.get(document, classes[0])
        if cls not in classes:
            return classes[0]
        return cls

    return _fn


# ---------------------------------------------------------------------------
# Scored (SEM_TOPK) workloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoredWorkload:
    """Synthetic workload for SEM_TOPK with deterministic ``true_score``."""

    documents: List[str]
    predicate: str
    true_scores: List[float]

    def __len__(self) -> int:
        return len(self.documents)

    def top_k_indices(self, k: int) -> List[int]:
        """Indices of the top-``k`` documents by descending true score (ties
        broken by index)."""
        order = sorted(
            range(len(self.documents)),
            key=lambda i: (-self.true_scores[i], i),
        )
        return order[:k]


def make_scored_workload(
    n_documents: int = 1000,
    distribution: str = "uniform",
    seed: int = 0,
) -> ScoredWorkload:
    """Construct a scored workload whose true scores are deterministic.

    Parameters
    ----------
    distribution
        ``"uniform"`` for U[0, 1], ``"beta_2_5"`` for a right-skewed Beta
        (most documents irrelevant, a few highly relevant).
    """
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        scores = rng.random(n_documents)
    elif distribution == "beta_2_5":
        scores = rng.beta(2.0, 5.0, size=n_documents)
    elif distribution == "beta_5_2":
        scores = rng.beta(5.0, 2.0, size=n_documents)
    else:
        raise ValueError(f"unknown distribution {distribution!r}")
    scores = scores.clip(0.0, 1.0)

    documents: List[str] = []
    for s in scores:
        kw = str(rng.choice(_CATEGORICAL_KEYWORDS))
        body = f"Score {s:.3f} report about {kw}."
        filler = str(rng.choice(_NEUTRAL_FILLERS))
        documents.append(f"{body} {filler}")

    return ScoredWorkload(
        documents=documents,
        predicate="rate how strongly the document complains, on a 0-1 scale",
        true_scores=[float(s) for s in scores],
    )


def true_score_fn(
    workload: ScoredWorkload,
) -> Callable[[str, str], float]:
    """Build a deterministic ``score_fn`` for ``MockLLMClient`` from a
    :class:`ScoredWorkload`."""
    doc_to_score = {
        doc: float(s)
        for doc, s in zip(workload.documents, workload.true_scores)
    }

    def _fn(_predicate: str, document: str) -> float:
        return doc_to_score.get(document, 0.0)

    return _fn


def workload_zoo(seed: int = 0, n_documents: int = 5000) -> Dict[str, SyntheticWorkload]:
    """A suite of workloads spanning the selectivity range.

    The names are used as keys in M1 KPI tables. The selectivity points
    are chosen to span the regimes where Hoeffding and Empirical
    Bernstein behave differently (very small / small / mid / large /
    very large p).
    """
    return {
        "rare_p=0.02": make_review_workload(
            n_documents=n_documents, target_proportion=0.02, seed=seed
        ),
        "low_p=0.10": make_review_workload(
            n_documents=n_documents, target_proportion=0.10, seed=seed + 1
        ),
        "med_p=0.30": make_review_workload(
            n_documents=n_documents, target_proportion=0.30, seed=seed + 2
        ),
        "balanced_p=0.50": make_review_workload(
            n_documents=n_documents, target_proportion=0.50, seed=seed + 3
        ),
        "high_p=0.90": make_review_workload(
            n_documents=n_documents, target_proportion=0.90, seed=seed + 4
        ),
    }
