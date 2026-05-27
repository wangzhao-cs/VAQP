"""``vaqp_count``: sample-based estimator for ``COUNT(SEM_FILTER(...))``.

This is the simplest decomposable aggregate from `the VAQP paper` §C1 and the
M1 milestone deliverable. Given a population ``D`` of documents and a
natural-language predicate, ``vaqp_count`` draws ``n`` uniform samples,
evaluates the predicate via the supplied ``LLMClient``, and returns a
point estimate of ``|{x in D : SEM_FILTER(x) = True}|`` together with a
two-sided confidence interval.

The CI radius is computed at the *proportion* level (``p_hat`` is in
``[0, 1]``) and then scaled by ``|D|`` to match the natural unit of the
count query. Three bound methods are supported:

* ``HOEFFDING`` — distribution-free, depends only on ``n`` and ``delta``.
* ``EMPIRICAL_BERNSTEIN`` — variance-aware, much tighter when ``p_hat`` is
  close to ``0`` or ``1`` (the typical regime for SEM_FILTER predicates).
* ``CLOPPER_PEARSON`` — exact binomial, recommended baseline for very
  small ``n`` or extreme proportions.

The estimator does **not** assume sampling with vs. without replacement is
identical; for ``n / |D| <= 0.05`` the difference is negligible and we
follow standard AQP practice of using with-replacement bounds. A finite
population correction (FPC) hook is left for M2.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from vaqp.audit.verifier import AuditConfig, AuditReport, run_audit
from vaqp.bounds import (
    clopper_pearson_interval,
    empirical_bernstein_radius,
    hoeffding_radius,
)
from vaqp.estimators.base import AggregateEstimate, BoundMethod
from vaqp.llm.interface import LLMClient


def _proportion_ci(
    labels: np.ndarray,
    delta: float,
    bound_method: BoundMethod,
    n_population: int = 0,
) -> tuple[float, float, float]:
    """Compute (p_hat, p_low, p_high) at the proportion level.

    When ``n_population > 0`` a finite-population correction (FPC) is
    applied: the CI radius is multiplied by ``sqrt((N - n) / N)``.
    """
    n = labels.shape[0]
    p_hat = float(labels.mean())

    # Finite-population correction factor (1.0 when N is unknown / 0).
    fpc = 1.0
    if n_population > 0 and n < n_population:
        fpc = math.sqrt((n_population - n) / n_population)

    if bound_method is BoundMethod.HOEFFDING:
        eps = hoeffding_radius(n, delta, b_range=1.0) * fpc
        return p_hat, max(0.0, p_hat - eps), min(1.0, p_hat + eps)

    if bound_method is BoundMethod.EMPIRICAL_BERNSTEIN:
        eps = empirical_bernstein_radius(labels, delta, b_range=1.0) * fpc
        return p_hat, max(0.0, p_hat - eps), min(1.0, p_hat + eps)

    if bound_method is BoundMethod.CLOPPER_PEARSON:
        k = int(labels.sum())
        lo, hi = clopper_pearson_interval(k, n, alpha=delta)
        # Apply FPC: shrink interval toward p_hat.
        lo = p_hat - (p_hat - lo) * fpc
        hi = p_hat + (hi - p_hat) * fpc
        return p_hat, max(0.0, lo), min(1.0, hi)

    raise ValueError(f"unknown bound_method: {bound_method!r}")


def vaqp_count(
    population: Sequence[str],
    predicate: str,
    llm: LLMClient,
    *,
    sample_size: int,
    confidence: float = 0.95,
    bound_method: BoundMethod = BoundMethod.EMPIRICAL_BERNSTEIN,
    rng: Optional[np.random.Generator] = None,
    oracle: Optional[LLMClient] = None,
    audit_config: Optional[AuditConfig] = None,
) -> AggregateEstimate:
    """Estimate ``COUNT(SEM_FILTER(predicate, x) for x in population)``.

    Parameters
    ----------
    population
        The full set of documents to aggregate over. Sampling is uniform
        without replacement.
    predicate
        Natural-language predicate evaluated on each sampled document.
    llm
        The (cheap) LLM client used for the bulk of evaluations. In
        production this is typically a small / quantized model.
    sample_size
        Number of documents to sample. Must satisfy ``2 <= sample_size <=
        len(population)``.
    confidence
        Nominal confidence level for the returned CI (default 0.95).
    bound_method
        Concentration inequality used to compute the CI radius.
    rng
        Numpy random generator. Pass a seeded one for reproducibility.
    oracle
        Optional stronger LLM used by the C3 audit. Only consulted on the
        ``audit_config.audit_fraction`` slice of the sample. Pass ``None``
        to skip auditing entirely.
    audit_config
        Configuration of the model-agreement audit verifier. ``None`` means no
        audit is performed and ``AggregateEstimate.audit_report`` is
        ``None``.

    Returns
    -------
    AggregateEstimate
        Contains the count point estimate, two-sided CI at ``confidence``,
        and (optionally) the audit report.
    """
    n_pop = len(population)
    if n_pop == 0:
        raise ValueError("population is empty")
    if not 2 <= sample_size <= n_pop:
        raise ValueError(
            f"sample_size must satisfy 2 <= sample_size <= {n_pop}, got {sample_size}"
        )
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")

    rng = rng if rng is not None else np.random.default_rng()
    delta = 1.0 - confidence

    # Uniform sampling without replacement.
    indices = rng.choice(n_pop, size=sample_size, replace=False)
    sampled_docs: List[str] = [population[int(i)] for i in indices]

    # LLM evaluation.
    labels = np.array(
        [int(bool(llm.filter(predicate, doc).label)) for doc in sampled_docs],
        dtype=float,
    )

    p_hat, p_low, p_high = _proportion_ci(labels, delta, bound_method, n_population=n_pop)
    point = p_hat * n_pop
    ci = (p_low * n_pop, p_high * n_pop)

    audit_report: Optional[AuditReport] = None
    oracle_ci: Optional[tuple[float, float]] = None
    oracle_confidence: Optional[float] = None
    if audit_config is not None:
        if oracle is None:
            raise ValueError("audit_config provided but oracle is None")
        audit_report = run_audit(
            sampled_docs=sampled_docs,
            sampled_labels=labels.astype(int).tolist(),
            predicate=predicate,
            oracle=oracle,
            config=audit_config,
            rng=rng,
        )

        # ---------------- Bias-corrected oracle CI -----------------------
        # The audit certifies, with probability >= 1 - audit_alpha, that the
        # per-call agreement between cheap and oracle is at least
        # ``audit_report.agreement_lower``. The maximum count discrepancy
        # |C_cheap - C_oracle| is therefore bounded by
        #     N * (1 - agreement_lower)
        # at the same confidence. Combining with the §C2 statistical CI on
        # C_cheap via the union bound yields a CI for C_oracle with nominal
        # coverage 1 - alpha_stat - alpha_audit. The interval is clipped to
        # [0, N] because the count is integer-valued in that range.
        bias = float(n_pop) * (1.0 - audit_report.agreement_lower)
        bias = max(0.0, bias)
        oracle_low = max(0.0, ci[0] - bias)
        oracle_high = min(float(n_pop), ci[1] + bias)
        oracle_ci = (oracle_low, oracle_high)
        oracle_confidence = max(
            0.0, confidence - audit_config.audit_alpha
        )  # union bound

    return AggregateEstimate(
        point=point,
        ci=ci,
        confidence=confidence,
        n_samples=sample_size,
        n_population=n_pop,
        bound_method=bound_method,
        audit_report=audit_report,
        oracle_ci=oracle_ci,
        oracle_confidence=oracle_confidence,
    )
