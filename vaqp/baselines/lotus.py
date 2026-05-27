"""LOTUS baseline: point estimate only, no statistical guarantee.

LOTUS (Patel et al., Stanford) runs LLM calls on a sample and
extrapolates to the population. It provides no confidence interval —
we report a degenerate CI equal to the point estimate for interface
compatibility, which means coverage is 0 whenever the point estimate
is not exactly correct.

This baseline demonstrates the value of VAQP's statistical guarantees.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from vaqp.estimators.base import AggregateEstimate, BoundMethod
from vaqp.estimators.groupby import GroupByEstimate
from vaqp.estimators.topk import TopKEstimate
from vaqp.llm.interface import LLMClient


# ---------------------------------------------------------------------------
# SEM_FILTER
# ---------------------------------------------------------------------------

def lotus_count(
    *,
    population: Sequence[str],
    predicate: str,
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> AggregateEstimate:
    """LOTUS-style point estimate (no CI)."""
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)

    idx = rng.choice(n_pop, size=n, replace=False)
    positives = sum(
        1 for i in idx if bool(llm.filter(predicate, population[int(i)]).label)
    )
    p_hat = positives / n
    point = p_hat * n_pop

    # Degenerate CI = point estimate (no width).
    return AggregateEstimate(
        point=point,
        ci=(point, point),
        confidence=confidence,
        n_samples=n,
        n_population=n_pop,
        bound_method=BoundMethod.HOEFFDING,
    )


# ---------------------------------------------------------------------------
# SEM_GROUPBY
# ---------------------------------------------------------------------------

def lotus_groupby(
    *,
    population: Sequence[str],
    predicate: str,
    classes: Sequence[str],
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> GroupByEstimate:
    """LOTUS-style groupby point estimate (no CI)."""
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)
    class_list = list(classes)

    idx = rng.choice(n_pop, size=n, replace=False)
    class_counts_sample: Dict[str, int] = {c: 0 for c in class_list}
    for i in idx:
        label = str(llm.classify(predicate, population[int(i)], class_list).label)
        if label in class_counts_sample:
            class_counts_sample[label] += 1

    counts: Dict[str, float] = {}
    ci: Dict[str, Tuple[float, float]] = {}
    for c in class_list:
        val = (class_counts_sample[c] / n) * n_pop
        counts[c] = val
        ci[c] = (val, val)  # degenerate

    return GroupByEstimate(
        counts=counts,
        ci=ci,
        confidence=confidence,
        n_samples=n,
        n_population=n_pop,
        bound_method=BoundMethod.HOEFFDING,
    )


# ---------------------------------------------------------------------------
# SEM_TOPK
# ---------------------------------------------------------------------------

def lotus_topk(
    *,
    population: Sequence[str],
    predicate: str,
    k: int,
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> TopKEstimate:
    """LOTUS-style top-k point estimate (degenerate rank CI)."""
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)

    idx = rng.choice(n_pop, size=n, replace=False)
    scores = np.array([
        float(llm.score(predicate, population[int(i)]).label) for i in idx
    ])

    k_eff = min(k, n)
    order = np.argsort(scores)[::-1][:k_eff]
    top_indices = [int(idx[j]) for j in order]
    top_scores = [float(scores[j]) for j in order]
    threshold = top_scores[-1] if top_scores else 0.0

    # Degenerate rank CI: point estimate only.
    n_above = int(np.sum(scores >= threshold - 1e-12))
    point_rank = int(round(n_above / n * n_pop))
    point_rank = max(1, min(n_pop, point_rank))

    return TopKEstimate(
        top_indices=top_indices,
        top_scores=top_scores,
        threshold=threshold,
        rank_ci=(point_rank, point_rank),  # degenerate
        confidence=confidence,
        k=k,
        n_samples=n,
        n_population=n_pop,
    )
