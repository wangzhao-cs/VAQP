"""TREC-COVID workload loader — D3.

Source: BEIR's ``BeIR/trec-covid`` (corpus + queries) and
``BeIR/trec-covid-qrels`` (relevance judgments). The dataset has

* **50 queries** (e.g. ``"what is the origin of COVID-19"``)
* **171,332 corpus passages** (CORD-19 derived, each with title + text)
* **66,336 qrels** (query, doc, relevance ∈ {0, 1, 2}; a few stray -1
  entries are discarded)

For SEM_TOPK we treat each query as one workload: the population is
the set of *judged* documents for that query (typically ~1,300), the
predicate is the query string, and the per-document ground-truth score
is the relevance grade. This gives clean rank-CI experiments with
real-world relevance ties (~63% of judged docs have grade 0).

The loader exposes :class:`ScoredWorkload` — duck-type compatible with
the existing M2 SEM_TOPK pipeline — so no changes to ``vaqp_topk`` /
``m2_topk_coverage.py`` are needed downstream.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow.parquet as pq

from vaqp.data.workload import ScoredWorkload


_DEFAULT_TREC_ROOT = Path(
    os.environ.get(
        "VAQP_TREC_COVID_ROOT",
        "data/beir_trec_covid",
    )
)
_DEFAULT_QRELS_ROOT = Path(
    os.environ.get(
        "VAQP_TREC_COVID_QRELS_ROOT",
        "data/beir_trec_covid_qrels",
    )
)


@lru_cache(maxsize=1)
def _load_corpus_dict(root: str) -> Dict[str, str]:
    """Return a doc_id -> "title. text" string map from corpus parquet."""
    base = Path(root)
    table = pq.read_table(base / "corpus" / "corpus-00000-of-00001.parquet")
    rows = table.to_pylist()
    out: Dict[str, str] = {}
    for r in rows:
        title = (r.get("title") or "").strip()
        text = (r.get("text") or "").strip()
        if title and text:
            out[r["_id"]] = f"{title}. {text}"
        else:
            out[r["_id"]] = title or text
    return out


@lru_cache(maxsize=1)
def _load_queries_dict(root: str) -> Dict[str, str]:
    """Return a query_id -> query_text map from queries parquet."""
    base = Path(root)
    table = pq.read_table(base / "queries" / "queries-00000-of-00001.parquet")
    return {str(r["_id"]): str(r["text"]) for r in table.to_pylist()}


@lru_cache(maxsize=1)
def _load_qrels_dict(root: str) -> Dict[str, Dict[str, int]]:
    """Return query_id -> {doc_id: relevance} mapping (excluding rel=-1)."""
    path = Path(root) / "test.tsv"
    out: Dict[str, Dict[str, int]] = {}
    with path.open() as fh:
        next(fh)  # skip header
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            qid, did, rel = parts[0], parts[1], int(parts[2])
            if rel < 0:
                continue
            out.setdefault(qid, {})[did] = rel
    return out


def list_trec_covid_queries(
    *,
    trec_root: Optional[Path] = None,
    qrels_root: Optional[Path] = None,
    min_n_judged: int = 0,
) -> List[Tuple[str, str, int, int]]:
    """List queries as ``(query_id, query_text, n_judged, n_relevant)``.

    A document is counted as ``relevant`` if its qrels grade is >= 1
    (BEIR convention; grade 2 is "highly relevant").
    """
    trec_root = trec_root or _DEFAULT_TREC_ROOT
    qrels_root = qrels_root or _DEFAULT_QRELS_ROOT
    queries = _load_queries_dict(str(trec_root))
    qrels = _load_qrels_dict(str(qrels_root))
    out: List[Tuple[str, str, int, int]] = []
    for qid, qtext in queries.items():
        judged = qrels.get(qid, {})
        n_relevant = sum(1 for r in judged.values() if r >= 1)
        if len(judged) < min_n_judged:
            continue
        out.append((qid, qtext, len(judged), n_relevant))
    return sorted(out, key=lambda x: int(x[0]))


def load_trec_covid_topk(
    query_id: str,
    *,
    trec_root: Optional[Path] = None,
    qrels_root: Optional[Path] = None,
) -> ScoredWorkload:
    """Build one SEM_TOPK workload from a single TREC-COVID query.

    Population is the set of judged documents for that query (relevance
    >= 0 from qrels). Documents are ``"<title>. <text>"`` strings.
    Ground-truth scores are the relevance grades (0 / 1 / 2) cast to
    float.

    Parameters
    ----------
    query_id
        Query identifier (e.g. ``"1"`` for "what is the origin of
        COVID-19"). Use :func:`list_trec_covid_queries` to enumerate.
    """
    trec_root = trec_root or _DEFAULT_TREC_ROOT
    qrels_root = qrels_root or _DEFAULT_QRELS_ROOT

    queries = _load_queries_dict(str(trec_root))
    qrels_all = _load_qrels_dict(str(qrels_root))
    if query_id not in queries:
        raise KeyError(f"query_id {query_id!r} not in TREC-COVID queries")
    if query_id not in qrels_all:
        raise KeyError(f"no qrels for query_id {query_id!r}")
    judged = qrels_all[query_id]

    corpus = _load_corpus_dict(str(trec_root))

    documents: List[str] = []
    scores: List[float] = []
    missing = 0
    for doc_id, rel in judged.items():
        text = corpus.get(doc_id)
        if text is None:
            missing += 1
            continue
        documents.append(text)
        scores.append(float(rel))
    if missing:
        # BEIR's qrels can reference docs absent from the corpus parquet
        # if the corpus was filtered; report once for transparency.
        print(
            f"[trec_covid] query={query_id}: dropped {missing} qrels entries "
            f"missing from corpus ({len(documents)} kept)"
        )

    predicate = (
        f"Rate how strongly this passage answers the query "
        f"\"{queries[query_id]}\" on a 0-1 scale, where 1 means it directly "
        "and authoritatively answers the query."
    )
    return ScoredWorkload(
        documents=documents,
        predicate=predicate,
        true_scores=scores,
    )
