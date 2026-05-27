"""Naive baseline: uniform random sample + Wald confidence interval.

The simplest possible approach:
  - Draw ``n`` documents uniformly at random.
  - Evaluate the LLM on each.
  - Scale proportions up to the population.
  - CI via the Wald (normal-approximation) interval.

This is the lower bar every statistical estimator should beat on CI width
while maintaining equivalent coverage.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats

from vaqp.estimators.base import AggregateEstimate, BoundMethod
from vaqp.estimators.groupby import GroupByEstimate
from vaqp.estimators.topk import TopKEstimate
from vaqp.llm.interface import LLMClient


# ---------------------------------------------------------------------------
# SEM_FILTER  →  count
# ---------------------------------------------------------------------------

def naive_count(
    *,
    population: Sequence[str],
    predicate: str,
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> AggregateEstimate:
    """Uniform-sample count with Wald CI."""
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)

    idx = rng.choice(n_pop, size=n, replace=False)
    positives = sum(
        1 for i in idx if bool(llm.filter(predicate, population[int(i)]).label)
    )
    p_hat = positives / n
    point = p_hat * n_pop

    # Wald CI with finite-population correction.
    z = sp_stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    fpc = max(0.0, (n_pop - n) / n_pop)  # finite-population correction
    se = np.sqrt(p_hat * (1.0 - p_hat) / n * fpc) * n_pop
    ci = (max(0.0, point - z * se), min(float(n_pop), point + z * se))

    return AggregateEstimate(
        point=point,
        ci=ci,
        confidence=confidence,
        n_samples=n,
        n_population=n_pop,
        bound_method=BoundMethod.HOEFFDING,  # label for comparison
    )


# ---------------------------------------------------------------------------
# SEM_GROUPBY  →  per-class counts
# ---------------------------------------------------------------------------

def naive_groupby(
    *,
    population: Sequence[str],
    predicate: str,
    classes: Sequence[str],
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> GroupByEstimate:
    """Uniform-sample groupby with Wald CI + Bonferroni."""
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)
    K = len(classes)

    idx = rng.choice(n_pop, size=n, replace=False)
    class_counts_sample: Dict[str, int] = {c: 0 for c in classes}
    for i in idx:
        label = str(llm.classify(predicate, population[int(i)], list(classes)).label)
        if label in class_counts_sample:
            class_counts_sample[label] += 1

    # Per-class Wald CI with Bonferroni.
    alpha_per = (1.0 - confidence) / K
    z = sp_stats.norm.ppf(1.0 - alpha_per / 2.0)
    fpc = max(0.0, (n_pop - n) / n_pop)

    counts: Dict[str, float] = {}
    ci: Dict[str, Tuple[float, float]] = {}
    for c in classes:
        p_hat = class_counts_sample[c] / n
        counts[c] = p_hat * n_pop
        se = np.sqrt(p_hat * (1.0 - p_hat) / n * fpc) * n_pop
        ci[c] = (max(0.0, counts[c] - z * se), min(float(n_pop), counts[c] + z * se))

    return GroupByEstimate(
        counts=counts,
        ci=ci,
        confidence=confidence,
        n_samples=n,
        n_population=n_pop,
        bound_method=BoundMethod.HOEFFDING,
    )


# ---------------------------------------------------------------------------
# SEM_TOPK  →  top-k with trivial rank CI
# ---------------------------------------------------------------------------

def naive_topk(
    *,
    population: Sequence[str],
    predicate: str,
    k: int,
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> TopKEstimate:
    """Uniform-sample top-k with Wald rank CI."""
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)

    idx = rng.choice(n_pop, size=n, replace=False)
    scores = np.array([
        float(llm.score(predicate, population[int(i)]).label) for i in idx
    ])

    # Pick top-k from sample.
    k_eff = min(k, n)
    order = np.argsort(scores)[::-1][:k_eff]
    top_indices = [int(idx[j]) for j in order]
    top_scores = [float(scores[j]) for j in order]
    threshold = top_scores[-1] if top_scores else 0.0

    # Wald rank CI: proportion of sample at-or-above threshold → scale.
    n_above = int(np.sum(scores >= threshold - 1e-12))
    p_hat = n_above / n
    z = sp_stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    fpc = max(0.0, (n_pop - n) / n_pop)
    se = np.sqrt(p_hat * (1.0 - p_hat) / n * fpc) * n_pop
    point_rank = p_hat * n_pop
    rank_low = max(1, int(np.floor(point_rank - z * se)))
    rank_high = min(n_pop, int(np.ceil(point_rank + z * se)))

    return TopKEstimate(
        top_indices=top_indices,
        top_scores=top_scores,
        threshold=threshold,
        rank_ci=(rank_low, rank_high),
        confidence=confidence,
        k=k,
        n_samples=n,
        n_population=n_pop,
    )
