"""SEM_TOPK: top-k retrieval with a statistical rank guarantee (M2).

Given a population of ``N`` documents, a real-valued cheap-LLM scoring
predicate ``S(d) ∈ [0, 1]`` and a budget ``n`` of cheap-LLM calls, we
return:

1. The cheap-LLM's top-``k`` documents *within the sample*.
2. A score threshold ``tau`` such that, in expectation, exactly ``k``
   documents in the full population have ``S(d) >= tau``.
3. A two-sided confidence interval on the **population rank** of ``tau``:
   with probability ``>= confidence`` the number of population documents
   above ``tau`` lies in ``[rank_low, rank_high]``.

This is the cheap-only "score-pass" of SUPG. The verify-pass (re-running
``oracle.score`` on candidates near the threshold) is conceptually a
follow-up call by the user; we keep the estimator surface narrow so M2
covers a single, well-defined statistical object: the rank CI of a
sample-quantile threshold.

The rank CI follows from inverting Clopper-Pearson on
``Bin(n, p)`` where ``p`` is the unknown population fraction with
``S(d) >= tau``. We multiply by ``N`` to recover ranks. This is the same
construction used in TODS-2020 SUPG and is exact (non-asymptotic).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from vaqp.audit.verifier import AuditConfig, AuditReport, AuditVerdict
from vaqp.bounds import binomial_lower_bound, clopper_pearson_interval
from vaqp.llm.interface import LLMClient


@dataclass(frozen=True)
class TopKEstimate:
    """Result of :func:`vaqp_topk`.

    Attributes
    ----------
    top_indices
        Indices into the **input population** of the top-``k`` documents
        in the cheap-LLM-scored sample, sorted by descending cheap score.
        These are the estimator's "best guess" answer when no oracle
        verify-pass is run.
    top_scores
        The cheap LLM scores of ``top_indices`` (same order).
    threshold
        Score cutoff used to define the candidate set: the smallest cheap
        score among ``top_indices``.
    rank_ci
        Two-sided ``(rank_low, rank_high)`` confidence interval on the
        population rank of ``threshold`` at level ``confidence``: with
        probability ``>= confidence`` the number of *population*
        documents whose true cheap score is ``>= threshold`` lies in this
        interval.
    confidence
        Nominal confidence of ``rank_ci``.
    k
        Requested ``k``.
    n_samples
        Number of cheap LLM calls actually consumed.
    n_population
        Total population size.
    """

    top_indices: List[int]
    top_scores: List[float]
    threshold: float
    rank_ci: Tuple[int, int]
    confidence: float
    k: int
    n_samples: int
    n_population: int
    audit_report: Optional[AuditReport] = None
    oracle_rank_ci: Optional[Tuple[int, int]] = None
    oracle_confidence: Optional[float] = None

    def covers(self, true_rank: int) -> bool:
        """Whether ``rank_ci`` covers ``true_rank``."""
        low, high = self.rank_ci
        return low <= int(true_rank) <= high

    def oracle_covers(self, true_rank: int) -> bool:
        """Whether the bias-corrected oracle rank CI covers ``true_rank``."""
        if self.oracle_rank_ci is None:
            return False
        low, high = self.oracle_rank_ci
        return low <= int(true_rank) <= high


def vaqp_topk(
    *,
    population: Sequence[str],
    predicate: str,
    k: int,
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
    oracle: Optional[LLMClient] = None,
    audit_config: Optional[AuditConfig] = None,
) -> TopKEstimate:
    """Estimate top-``k`` with a population-rank confidence interval.

    Parameters mirror :func:`vaqp_count`. The ``llm`` must implement
    ``score(predicate, document)`` returning a float in ``[0, 1]``.

    The returned ``top_indices`` are *sample-local*: they are the
    sample's top-``k`` mapped back to population indices. The returned
    ``rank_ci`` quantifies how many population documents fall above the
    sample's ``k``-th score, which is the right object to read for
    questions like "how many true top-k docs are below my threshold?".
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if not (0 < confidence < 1):
        raise ValueError("confidence must lie in (0, 1)")

    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    if n_pop == 0:
        raise ValueError("population must be non-empty")
    if k > n_pop:
        raise ValueError("k cannot exceed population size")
    sample_size = min(sample_size, n_pop)

    sample_idx = rng.choice(n_pop, size=sample_size, replace=False)
    sampled_docs = [population[int(i)] for i in sample_idx]
    cheap_scores = np.array(
        [float(llm.score(predicate, doc).label) for doc in sampled_docs],
        dtype=float,
    )

    # Sort sample by descending cheap score.
    order = np.argsort(-cheap_scores, kind="stable")
    # The threshold is the k_target-th order statistic in the sample where
    # k_target = max(1, round(k * sample_size / N)). When the sample is
    # smaller than the requested k, we fall back to k_target = sample_size.
    target_frac = k / n_pop
    k_target = max(1, int(round(target_frac * sample_size)))
    k_target = min(k_target, sample_size)
    top_local = order[:k_target]
    top_indices = [int(sample_idx[int(j)]) for j in top_local]
    top_scores = [float(cheap_scores[int(j)]) for j in top_local]
    threshold = float(min(top_scores))

    # Rank CI: invert Bin(n, p) where p is the unknown population fraction
    # with cheap-score >= threshold. The empirical successes are *all*
    # sample docs whose score is >= the threshold (not just ``k_target``);
    # under ties at the threshold this count is strictly larger and is
    # what keeps the CI valid as a CI for "# population docs with
    # score >= threshold". A small numerical tolerance handles float
    # representation of equal scores.
    n_at_or_above = int(np.sum(cheap_scores >= threshold - 1e-12))
    delta = 1.0 - confidence
    p_low, p_high = clopper_pearson_interval(
        k=int(n_at_or_above), n=int(sample_size), alpha=delta
    )
    rank_low = max(1, int(np.floor(p_low * n_pop)))
    rank_high = min(n_pop, int(np.ceil(p_high * n_pop)))

    # ----------------------- audit + bias correction -----------------------
    audit_report: Optional[AuditReport] = None
    oracle_rank_ci: Optional[Tuple[int, int]] = None
    oracle_confidence: Optional[float] = None
    if audit_config is not None:
        if oracle is None:
            raise ValueError("audit_config provided but oracle is None")
        audit_report = _score_audit(
            sampled_docs=sampled_docs,
            cheap_scores=cheap_scores,
            threshold=threshold,
            predicate=predicate,
            oracle=oracle,
            config=audit_config,
            rng=rng,
        )
        # Bias bound: |R_cheap(τ) - R_oracle(τ)| <= N * (1 - p_L)
        bias = max(0, int(np.ceil(n_pop * (1.0 - audit_report.agreement_lower))))
        oracle_rank_ci = (
            max(1, rank_low - bias),
            min(n_pop, rank_high + bias),
        )
        oracle_confidence = max(0.0, confidence - audit_config.audit_alpha)

    return TopKEstimate(
        top_indices=top_indices,
        top_scores=top_scores,
        threshold=threshold,
        rank_ci=(rank_low, rank_high),
        confidence=confidence,
        k=k,
        n_samples=sample_size,
        n_population=n_pop,
        audit_report=audit_report,
        oracle_rank_ci=oracle_rank_ci,
        oracle_confidence=oracle_confidence,
    )


def _score_audit(
    *,
    sampled_docs: Sequence[str],
    cheap_scores: np.ndarray,
    threshold: float,
    predicate: str,
    oracle: LLMClient,
    config: AuditConfig,
    rng: np.random.Generator,
) -> AuditReport:
    """Threshold-crossing agreement audit for SEM_TOPK.

    For each audited document, we check whether the cheap and oracle LLMs
    agree on which side of ``threshold`` the score falls:

        agree_i = 1  if  (cheap_i >= τ) == (oracle_i >= τ)

    The Clopper-Pearson lower bound on the agreement rate bounds the
    maximum rank discrepancy between cheap and oracle at any threshold.
    """
    n_sample = len(sampled_docs)
    n_audit = max(1, int(round(config.audit_fraction * n_sample)))
    n_audit = min(n_audit, n_sample)
    audit_idx = rng.choice(n_sample, size=n_audit, replace=False)

    n_agree = 0
    disagreements: List[int] = []
    tol = 1e-12
    for j in audit_idx:
        j = int(j)
        doc = sampled_docs[j]
        cheap_above = cheap_scores[j] >= threshold - tol
        oracle_score = float(oracle.score(predicate, doc).label)
        oracle_above = oracle_score >= threshold - tol
        if cheap_above == oracle_above:
            n_agree += 1
        else:
            disagreements.append(j)

    agreement_rate = n_agree / n_audit
    agreement_lower = binomial_lower_bound(
        k=n_agree, n=n_audit, alpha=config.audit_alpha
    )
    verdict = (
        AuditVerdict.SAFE
        if agreement_lower >= config.min_agreement_lower
        else AuditVerdict.UNSAFE
    )
    return AuditReport(
        n_audited=n_audit,
        n_agreements=n_agree,
        agreement_rate=agreement_rate,
        agreement_lower=agreement_lower,
        verdict=verdict,
        config=config,
        disagreements=disagreements,
    )
