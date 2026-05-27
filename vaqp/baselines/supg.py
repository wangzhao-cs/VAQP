"""SUPG baseline: proxy-guided sampling (Kang et al., TODS 2020).

SUPG uses a cheap proxy model to pre-score all documents, then draws
samples guided by the proxy to reduce variance. For SEM_FILTER it
stratifies the population into high/low proxy-confidence strata and
applies Hoeffding per stratum. For SEM_TOPK it uses the proxy ranking
to set a recall-target threshold.

In our implementation the "proxy" is the same cheap LLM called with
``score()`` on the full population (or a pre-computed score vector).
The expensive "oracle" calls are ``filter()`` on the sampled subset.
This matches SUPG's two-model cascade exactly.

Key difference from VAQP: SUPG needs proxy scores on the *entire*
population before sampling, so cost = N cheap scores + n expensive
filter calls. VAQP only uses n cheap calls total.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats

from vaqp.estimators.base import AggregateEstimate, BoundMethod
from vaqp.estimators.topk import TopKEstimate
from vaqp.llm.interface import LLMClient


# ---------------------------------------------------------------------------
# SEM_FILTER  →  count via stratified sampling
# ---------------------------------------------------------------------------

def supg_count(
    *,
    population: Sequence[str],
    predicate: str,
    llm: LLMClient,
    proxy_scores: Sequence[float],
    sample_size: int,
    confidence: float = 0.95,
    proxy_threshold: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> AggregateEstimate:
    """SUPG-style stratified count estimator.

    Parameters
    ----------
    proxy_scores
        Pre-computed proxy (cheap model) scores for every document in
        ``population``, in ``[0, 1]``.  Documents with
        ``proxy_scores[i] >= proxy_threshold`` are assigned to the
        "high-confidence" stratum.
    proxy_threshold
        Split point for the two strata (default 0.5).
    """
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)
    ps = np.asarray(proxy_scores, dtype=float)

    # Split into strata.
    high_idx = np.where(ps >= proxy_threshold)[0]
    low_idx = np.where(ps < proxy_threshold)[0]
    N_h, N_l = len(high_idx), len(low_idx)

    # Neyman allocation: allocate proportionally to stratum size × variance.
    # Proxy-estimated variance: p(1-p) with p = mean proxy in stratum.
    p_h = float(np.mean(ps[high_idx])) if N_h > 0 else 0.5
    p_l = float(np.mean(ps[low_idx])) if N_l > 0 else 0.5
    var_h = p_h * (1.0 - p_h)
    var_l = p_l * (1.0 - p_l)
    w_h = N_h * np.sqrt(var_h + 1e-12)
    w_l = N_l * np.sqrt(var_l + 1e-12)
    total_w = w_h + w_l
    n_h = max(1, min(N_h, int(round(n * w_h / total_w)))) if N_h > 0 else 0
    n_l = max(1, min(N_l, n - n_h)) if N_l > 0 else 0
    n_h = n - n_l  # adjust

    # Sample within each stratum.
    count_h = 0
    if n_h > 0 and N_h > 0:
        sel_h = rng.choice(N_h, size=min(n_h, N_h), replace=False)
        for j in sel_h:
            if bool(llm.filter(predicate, population[int(high_idx[j])]).label):
                count_h += 1
    count_l = 0
    if n_l > 0 and N_l > 0:
        sel_l = rng.choice(N_l, size=min(n_l, N_l), replace=False)
        for j in sel_l:
            if bool(llm.filter(predicate, population[int(low_idx[j])]).label):
                count_l += 1

    # Stratified estimate.
    p_hat_h = count_h / max(n_h, 1)
    p_hat_l = count_l / max(n_l, 1)
    point = p_hat_h * N_h + p_hat_l * N_l

    # Hoeffding-based CI per stratum, combined via union bound.
    alpha = 1.0 - confidence
    # Per stratum Hoeffding: P(|p̂-p| > t) <= 2*exp(-2*n*t^2)
    # Solve for t at alpha/2 per stratum (union bound for 2 strata).
    t_h = np.sqrt(np.log(4.0 / alpha) / (2.0 * max(n_h, 1)))
    t_l = np.sqrt(np.log(4.0 / alpha) / (2.0 * max(n_l, 1)))
    ci_low = max(0.0, (p_hat_h - t_h) * N_h + (p_hat_l - t_l) * N_l)
    ci_high = min(float(n_pop), (p_hat_h + t_h) * N_h + (p_hat_l + t_l) * N_l)

    return AggregateEstimate(
        point=point,
        ci=(ci_low, ci_high),
        confidence=confidence,
        n_samples=n_h + n_l,
        n_population=n_pop,
        bound_method=BoundMethod.HOEFFDING,
    )


# ---------------------------------------------------------------------------
# SEM_TOPK  →  recall-target threshold
# ---------------------------------------------------------------------------

def supg_topk(
    *,
    population: Sequence[str],
    predicate: str,
    k: int,
    llm: LLMClient,
    proxy_scores: Sequence[float],
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> TopKEstimate:
    """SUPG-style top-k via proxy ranking + validation sample.

    Uses the proxy to rank documents, picks top-k by proxy, then
    validates a sample to build a Wald rank CI on the threshold.
    """
    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    n = min(sample_size, n_pop)
    ps = np.asarray(proxy_scores, dtype=float)

    # Proxy-based top-k: use proxy ranking directly.
    proxy_order = np.argsort(ps)[::-1]
    top_by_proxy = proxy_order[:k]
    threshold_proxy = float(ps[top_by_proxy[-1]])

    # Validate: draw a uniform sample, score with LLM.
    sample_idx = rng.choice(n_pop, size=n, replace=False)
    sample_scores = np.array([
        float(llm.score(predicate, population[int(i)]).label) for i in sample_idx
    ])

    # Threshold = proxy threshold; count sample docs with LLM score >= threshold.
    threshold = threshold_proxy
    n_above = int(np.sum(sample_scores >= threshold - 1e-12))
    p_hat = n_above / n

    z = sp_stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    fpc = max(0.0, (n_pop - n) / n_pop)
    se = np.sqrt(p_hat * (1.0 - p_hat) / n * fpc) * n_pop
    point_rank = p_hat * n_pop
    rank_low = max(1, int(np.floor(point_rank - z * se)))
    rank_high = min(n_pop, int(np.ceil(point_rank + z * se)))

    # Top indices/scores from the sample (re-rank by LLM score).
    k_eff = min(k, n)
    sample_order = np.argsort(sample_scores)[::-1][:k_eff]
    top_indices = [int(sample_idx[j]) for j in sample_order]
    top_scores = [float(sample_scores[j]) for j in sample_order]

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
