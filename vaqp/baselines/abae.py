"""ABae baseline: adaptive bootstrap sampling (Li et al.).

ABae adaptively decides when to stop sampling by monitoring the
bootstrap CI width. For fair comparison under a fixed sample budget,
we run the full budget and report the bootstrap CI.

For SEM_FILTER: bootstrap CI on the count.
For SEM_GROUPBY: bootstrap CI per class with Bonferroni.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from vaqp.estimators.base import AggregateEstimate, BoundMethod
from vaqp.estimators.groupby import GroupByEstimate
from vaqp.llm.interface import LLMClient


# ---------------------------------------------------------------------------
# SEM_FILTER  →  count via bootstrap CI
# ---------------------------------------------------------------------------

def abae_count(
    *,
    population: Sequence[str],
    predicate: str,
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> AggregateEstimate:
    """Bootstrap count estimator.

    Draws ``sample_size`` documents uniformly, evaluates the LLM, then
    uses the percentile bootstrap to form a CI on the population count.
    """
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)

    idx = rng.choice(n_pop, size=n, replace=False)
    labels = np.array([
        1 if bool(llm.filter(predicate, population[int(i)]).label) else 0
        for i in idx
    ], dtype=float)

    p_hat = float(np.mean(labels))
    point = p_hat * n_pop

    # Percentile bootstrap.
    alpha = 1.0 - confidence
    boot_counts = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        resample = rng.choice(labels, size=n, replace=True)
        boot_counts[b] = float(np.mean(resample)) * n_pop

    ci_low = float(np.percentile(boot_counts, 100.0 * alpha / 2.0))
    ci_high = float(np.percentile(boot_counts, 100.0 * (1.0 - alpha / 2.0)))
    ci_low = max(0.0, ci_low)
    ci_high = min(float(n_pop), ci_high)

    return AggregateEstimate(
        point=point,
        ci=(ci_low, ci_high),
        confidence=confidence,
        n_samples=n,
        n_population=n_pop,
        bound_method=BoundMethod.HOEFFDING,  # label for CSV compatibility
    )


# ---------------------------------------------------------------------------
# SEM_GROUPBY  →  per-class bootstrap CI with Bonferroni
# ---------------------------------------------------------------------------

def abae_groupby(
    *,
    population: Sequence[str],
    predicate: str,
    classes: Sequence[str],
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> GroupByEstimate:
    """Bootstrap groupby estimator with Bonferroni."""
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)
    K = len(classes)
    class_list = list(classes)

    idx = rng.choice(n_pop, size=n, replace=False)
    sample_labels: List[str] = []
    for i in idx:
        label = str(llm.classify(predicate, population[int(i)], class_list).label)
        sample_labels.append(label)

    # Per-class indicator arrays.
    indicators: Dict[str, np.ndarray] = {}
    for c in class_list:
        indicators[c] = np.array([1.0 if l == c else 0.0 for l in sample_labels])

    # Point estimates.
    counts: Dict[str, float] = {}
    for c in class_list:
        counts[c] = float(np.mean(indicators[c])) * n_pop

    # Bootstrap with Bonferroni: each class gets alpha/K.
    alpha_per = (1.0 - confidence) / K
    ci: Dict[str, Tuple[float, float]] = {}
    for c in class_list:
        boot_vals = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            resample = rng.choice(indicators[c], size=n, replace=True)
            boot_vals[b] = float(np.mean(resample)) * n_pop
        lo = max(0.0, float(np.percentile(boot_vals, 100.0 * alpha_per / 2.0)))
        hi = min(float(n_pop), float(np.percentile(boot_vals, 100.0 * (1.0 - alpha_per / 2.0))))
        ci[c] = (lo, hi)

    return GroupByEstimate(
        counts=counts,
        ci=ci,
        confidence=confidence,
        n_samples=n,
        n_population=n_pop,
        bound_method=BoundMethod.HOEFFDING,
    )
