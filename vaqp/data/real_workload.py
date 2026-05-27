"""Real-data workload containers for VLDB-track experiments.

These complement the synthetic ``SyntheticWorkload`` /
``CategoricalWorkload`` / ``ScoredWorkload`` containers by carrying
**externally provided** ground-truth labels (e.g. FEVER verdicts, Amazon
review metadata, BEIR qrels).

Design goals
------------
* **Duck-type compatibility**: ``LabeledFilterWorkload`` exposes the
  same attribute / method surface as :class:`SyntheticWorkload`
  (``documents``, ``predicate``, ``true_count``, ``true_proportion``,
  ``__len__``) so existing experiment helpers that take a
  ``SyntheticWorkload`` keep working without changes.
* **No re-derivation of truth**: the ground-truth count is computed once
  from the provided label list, never from a keyword rule.
* **Mock-LLM oracle helpers**: :func:`labeled_label_fn` builds a
  deterministic ``label_fn`` that mirrors the ground-truth labels, so a
  ``MockLLMClient`` can play the role of the perfect oracle in mock
  sanity runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Sequence


@dataclass(frozen=True)
class LabeledFilterWorkload:
    """A real-data workload for SEM_FILTER with explicit ground truth.

    Parameters
    ----------
    name
        Short identifier (e.g. ``"fever_verifiable"``) used in CSV /
        log output.
    documents
        Full population of textual documents (claims, reviews, ...).
    predicate
        Natural-language predicate string passed to the LLM.
    ground_truth_labels
        Length-N list of booleans giving the *ground-truth* answer for
        each document (``True`` ↔ predicate holds). Computed by the
        upstream dataset (e.g. FEVER ``verifiable`` flag).
    metadata
        Optional free-form dict for extra per-document attributes (e.g.
        FEVER ``label`` so the same loader can also feed a GROUPBY
        experiment without re-loading).
    """

    name: str
    documents: List[str]
    predicate: str
    ground_truth_labels: List[bool]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.documents) != len(self.ground_truth_labels):
            raise ValueError(
                f"documents ({len(self.documents)}) and "
                f"ground_truth_labels ({len(self.ground_truth_labels)}) "
                "must have equal length"
            )

    @property
    def true_count(self) -> int:
        return int(sum(1 for x in self.ground_truth_labels if x))

    @property
    def true_proportion(self) -> float:
        n = len(self.documents)
        return self.true_count / n if n > 0 else 0.0

    def __len__(self) -> int:
        return len(self.documents)


def labeled_label_fn(
    workload: LabeledFilterWorkload,
) -> Callable[[str, str], bool]:
    """Build a deterministic ``label_fn`` for :class:`MockLLMClient`.

    The returned closure looks up ``document`` in the workload's label
    table and returns the stored boolean. Falls back to ``False`` for
    unknown documents (which should never happen if you only pass
    ``workload.documents`` through). Useful when you want a mock LLM
    that behaves as the perfect oracle on a real-data workload, e.g.
    for cheap dry-runs of an experiment harness before spending real
    LLM calls.
    """
    doc_to_label = {
        doc: bool(lab)
        for doc, lab in zip(workload.documents, workload.ground_truth_labels)
    }

    def _fn(_predicate: str, document: str) -> bool:
        return doc_to_label.get(document, False)

    return _fn


def labeled_classify_fn_from_classes(
    documents: Sequence[str],
    true_classes: Sequence[str],
) -> Callable[[str, str, Sequence[str]], str]:
    """Build a deterministic ``classify_fn`` for :class:`MockLLMClient`.

    Parameters
    ----------
    documents
        Documents in the same order as ``true_classes``.
    true_classes
        Per-document gold class label.

    The returned function looks up the document's gold class, falling
    back to the first class in the requested ``classes`` argument if the
    document is unknown (this should never trigger in normal usage).
    """
    doc_to_cls = {doc: str(cls) for doc, cls in zip(documents, true_classes)}

    def _fn(_predicate: str, document: str, classes: Sequence[str]) -> str:
        cls = doc_to_cls.get(document)
        if cls is None or cls not in classes:
            return classes[0]
        return cls

    return _fn
