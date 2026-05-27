"""FEVER (Fact Extraction and VERification) workload loader — D2.

Source: ``copenlu/fever_gold_evidence`` HuggingFace dataset. The dataset
ships three jsonl splits (``train``, ``valid``, ``test``); each row has
the keys::

    claim         : str  -- the natural-language claim
    label         : str  -- one of {SUPPORTS, REFUTES, NOT ENOUGH INFO}
    verifiable    : str  -- one of {VERIFIABLE, NOT VERIFIABLE}
    evidence      : list -- gold evidence triples (unused here)
    id, original_id

We expose two loaders matching the two M2 algorithm tracks:

* :func:`load_fever_filter` — SEM_FILTER on ``verifiable``: the
  predicate asks the LLM whether the claim is verifiable from common
  knowledge. Ground truth is the binary ``verifiable`` flag.
* :func:`load_fever_groupby` — SEM_GROUPBY on ``label``: the predicate
  asks the LLM to classify the claim's verdict into 3 classes.

Both loaders sample ``n_documents`` rows with a fixed seed for
reproducibility, dropping anything outside the standard label set so
the ground truth stays clean.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.data.workload import CategoricalWorkload


_DEFAULT_ROOT = Path(
    os.environ.get(
        "VAQP_FEVER_ROOT",
        "data/copenlu_fever_gold_evidence",
    )
)

_VALID_LABELS: Tuple[str, ...] = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
_VALID_VERIFIABLE: Tuple[str, ...] = ("VERIFIABLE", "NOT VERIFIABLE")

_FILTER_PREDICATE = (
    "Is this claim verifiable from common knowledge or widely available "
    "encyclopedic facts? Answer YES if the claim can be verified or "
    "refuted from standard reference material; answer NO if it requires "
    "private, speculative, or unavailable evidence."
)
_GROUPBY_PREDICATE = (
    "Classify the truth status of this claim into one of three classes: "
    "SUPPORTS (the claim is well-supported by common knowledge), REFUTES "
    "(the claim contradicts common knowledge), or NOT_ENOUGH_INFO (the "
    "available evidence is insufficient to decide)."
)


def _iter_split(root: Path, split: str):
    """Yield parsed json rows from one of the three jsonl splits."""
    fname = {"train": "train.jsonl", "valid": "valid.jsonl", "test": "test.jsonl"}[split]
    path = root / fname
    if not path.exists():
        raise FileNotFoundError(
            f"FEVER split {split!r} not found at {path}. "
            "Download with: hf download copenlu/fever_gold_evidence "
            "--repo-type dataset --local-dir <root>"
        )
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _read_rows(
    root: Path,
    split: str,
    n_documents: int,
    seed: int,
    require_label_in: Optional[Tuple[str, ...]] = None,
    require_verifiable: bool = False,
) -> List[dict]:
    rows: List[dict] = []
    for r in _iter_split(root, split):
        if require_label_in is not None and r.get("label") not in require_label_in:
            continue
        if require_verifiable and r.get("verifiable") not in _VALID_VERIFIABLE:
            continue
        rows.append(r)
    rng = random.Random(seed)
    rng.shuffle(rows)
    if n_documents <= 0 or n_documents > len(rows):
        return rows
    return rows[:n_documents]


def load_fever_filter(
    n_documents: int = 5000,
    *,
    split: str = "train",
    seed: int = 0,
    root: Optional[Path] = None,
) -> LabeledFilterWorkload:
    """Load FEVER as a SEM_FILTER workload on the ``verifiable`` flag.

    Parameters
    ----------
    n_documents
        Sample size. Default 5,000; pass ``-1`` to take the entire split.
    split
        One of ``train`` / ``valid`` / ``test``.
    seed
        Random seed for the deterministic shuffle.
    """
    root = Path(root) if root is not None else _DEFAULT_ROOT
    rows = _read_rows(
        root,
        split=split,
        n_documents=n_documents,
        seed=seed,
        require_verifiable=True,
    )
    documents = [str(r["claim"]) for r in rows]
    labels = [r["verifiable"] == "VERIFIABLE" for r in rows]
    return LabeledFilterWorkload(
        name=f"fever_verifiable_{split}_n{len(documents)}",
        documents=documents,
        predicate=_FILTER_PREDICATE,
        ground_truth_labels=labels,
        metadata={
            "source": "copenlu/fever_gold_evidence",
            "split": split,
            "verdict_per_doc": [str(r["label"]) for r in rows],
        },
    )


def load_fever_groupby(
    n_documents: int = 5000,
    *,
    split: str = "train",
    seed: int = 0,
    root: Optional[Path] = None,
) -> CategoricalWorkload:
    """Load FEVER as a 3-class SEM_GROUPBY workload on ``label``.

    Returns a :class:`CategoricalWorkload` with classes
    ``("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")``. The dataset's
    ``"NOT ENOUGH INFO"`` label is renamed to ``"NOT_ENOUGH_INFO"``
    (no spaces) to keep it parseable as a single token by the LLM.
    """
    root = Path(root) if root is not None else _DEFAULT_ROOT
    rows = _read_rows(
        root,
        split=split,
        n_documents=n_documents,
        seed=seed,
        require_label_in=_VALID_LABELS,
    )
    documents = [str(r["claim"]) for r in rows]
    classes = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")
    raw_to_norm = {
        "SUPPORTS": "SUPPORTS",
        "REFUTES": "REFUTES",
        "NOT ENOUGH INFO": "NOT_ENOUGH_INFO",
    }
    true_class = [raw_to_norm[r["label"]] for r in rows]
    counts = {c: sum(1 for x in true_class if x == c) for c in classes}
    return CategoricalWorkload(
        documents=documents,
        predicate=_GROUPBY_PREDICATE,
        classes=classes,
        true_class_per_doc=true_class,
        true_counts=counts,
    )
