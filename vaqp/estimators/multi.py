"""Multi-predicate aggregates via *shared sampling* (M4).

In many semantic-AQP workloads the same population is queried with several
predicates, e.g. "is this review negative AND about delivery AND mentions
price?". The framework can answer each predicate independently, but doing
so

* duplicates the random sampling overhead, and
* makes it impossible to put a CI on conjunctions like
  ``count(Q1 ∧ Q2 ∧ Q3)`` because each predicate sees a different sample.

VAQP M4 instead **shares the sample**: a single set of ``n`` document
indices is drawn once, every predicate is evaluated on those same ``n``
documents, and per-predicate CIs are reported at level
``1 - alpha/m`` (Bonferroni). The Bonferroni split delivers a *joint*
coverage guarantee — every predicate's CI covers its true count
simultaneously with probability ``>= 1 - alpha`` — at no extra LLM cost
beyond the per-predicate evaluations the user would have paid anyway.

The function ``vaqp_count_multi`` returns a :class:`MultiCountEstimate`
that exposes:

* ``per_predicate`` — a dict mapping predicate name to a standard
  :class:`AggregateEstimate`.
* ``conjunction_count`` and ``conjunction_ci`` — point estimate and CI
  for the conjunction ``predicate_1 ∧ ... ∧ predicate_m``, computed
  from the same shared sample using Empirical Bernstein.
* ``joint_confidence`` — the Bonferroni-corrected joint confidence.

This is the smallest object that demonstrates the M4 contribution:
joint inference that is *only* possible with shared sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from vaqp.estimators.base import AggregateEstimate, BoundMethod
from vaqp.estimators.count import _proportion_ci
from vaqp.llm.interface import LLMClient


@dataclass(frozen=True)
class MultiCountEstimate:
    """Joint result of :func:`vaqp_count_multi`."""

    per_predicate: Dict[str, AggregateEstimate]
    conjunction_count: float
    conjunction_ci: Tuple[float, float]
    joint_confidence: float
    n_samples: int
    n_population: int
    bound_method: BoundMethod

    def covers(self, true_counts: Dict[str, float]) -> bool:
        """Joint CI coverage check.

        Returns ``True`` iff every per-predicate CI covers its truth.
        Predicates absent from ``true_counts`` are treated as truth=0.
        """
        for name, est in self.per_predicate.items():
            if not est.covers(float(true_counts.get(name, 0.0))):
                return False
        return True


def vaqp_count_multi(
    *,
    population: Sequence[str],
    predicates: Dict[str, str],
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    bound_method: BoundMethod = BoundMethod.EMPIRICAL_BERNSTEIN,
    rng: Optional[np.random.Generator] = None,
) -> MultiCountEstimate:
    """Estimate ``count(P_i)`` for every predicate ``P_i`` on a shared sample.

    Parameters
    ----------
    population
        Documents to query.
    predicates
        ``{name: predicate_string}``. The names are returned verbatim in
        :class:`MultiCountEstimate.per_predicate`.
    llm
        Cheap client; ``filter(predicate, document)`` is called once per
        ``(predicate, sampled_document)`` pair (``m * sample_size`` calls
        total). Real backends usually share substantial prefix tokens so
        the marginal cost per extra predicate is small.
    sample_size, confidence, bound_method, rng
        As in :func:`vaqp_count`. The Bonferroni-corrected per-predicate
        confidence is ``1 - (1 - confidence)/m``.

    Returns
    -------
    MultiCountEstimate
        Per-predicate point + CI plus a CI for the conjunction.
    """
    if not predicates:
        raise ValueError("predicates must be non-empty")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if not (0 < confidence < 1):
        raise ValueError("confidence must lie in (0, 1)")

    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    if n_pop == 0:
        raise ValueError("population must be non-empty")
    sample_size = min(sample_size, n_pop)

    sample_idx = rng.choice(n_pop, size=sample_size, replace=False)
    sampled_docs = [population[int(i)] for i in sample_idx]

    m = len(predicates)
    alpha = 1.0 - confidence
    per_pred_delta = alpha / m
    per_pred_conf = 1.0 - per_pred_delta

    # Run cheap LLM on each (predicate, sampled_doc) pair.
    label_matrix = np.zeros((m, sample_size), dtype=float)
    name_order: List[str] = []
    for row, (name, predicate) in enumerate(predicates.items()):
        name_order.append(name)
        label_matrix[row] = [
            1.0 if bool(llm.filter(predicate, doc).label) else 0.0
            for doc in sampled_docs
        ]

    # Per-predicate CI at confidence 1 - alpha/m.
    per_predicate: Dict[str, AggregateEstimate] = {}
    for row, name in enumerate(name_order):
        labels = label_matrix[row]
        p_hat, p_low, p_high = _proportion_ci(
            labels, per_pred_delta, bound_method, n_population=n_pop
        )
        per_predicate[name] = AggregateEstimate(
            point=p_hat * n_pop,
            ci=(p_low * n_pop, p_high * n_pop),
            confidence=per_pred_conf,
            n_samples=sample_size,
            n_population=n_pop,
            bound_method=bound_method,
        )

    # Conjunction count: indicator is the per-row product across predicates.
    conj_indicator = label_matrix.prod(axis=0)
    p_hat, p_low, p_high = _proportion_ci(
        conj_indicator, per_pred_delta, bound_method, n_population=n_pop
    )
    conj_count = p_hat * n_pop
    conj_ci = (p_low * n_pop, p_high * n_pop)

    return MultiCountEstimate(
        per_predicate=per_predicate,
        conjunction_count=conj_count,
        conjunction_ci=conj_ci,
        joint_confidence=confidence,
        n_samples=sample_size,
        n_population=n_pop,
        bound_method=bound_method,
    )
