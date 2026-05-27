"""Concentration inequalities used by VAQP estimators.

This module deliberately implements the bounds from scratch (rather than
importing scipy helpers) so that the formulas line up exactly with the ones
that will appear in the paper.

References
----------
* Hoeffding, "Probability inequalities for sums of bounded random
  variables", 1963.
* Maurer & Pontil, "Empirical Bernstein Bounds and Sample Variance
  Penalization", COLT 2009.
* Clopper & Pearson, "The Use of Confidence or Fiducial Limits Illustrated
  in the Case of the Binomial", Biometrika 1934.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.stats import beta


def hoeffding_radius(n: int, delta: float, b_range: float = 1.0) -> float:
    """Two-sided Hoeffding radius for the sample mean of bounded random variables.

    Returns ``eps`` such that ``P(|X_bar - E[X]| >= eps) <= delta`` for n iid
    samples in ``[0, b_range]``.

    The formula is ``eps = b_range * sqrt(log(2/delta) / (2n))``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if b_range <= 0:
        raise ValueError("b_range must be positive")
    return b_range * math.sqrt(math.log(2.0 / delta) / (2.0 * n))


def empirical_bernstein_radius(
    samples: np.ndarray,
    delta: float,
    b_range: float = 1.0,
) -> float:
    """Two-sided Empirical Bernstein (Maurer & Pontil 2009) radius.

    Tighter than Hoeffding when the empirical variance is small (which is
    typical for SEM_FILTER predicates that select either a small or a large
    fraction of the dataset).

    The formula is

        eps = sqrt(2 * v_hat * log(2/delta) / n)
              + 7 * b_range * log(2/delta) / (3 * (n - 1))

    where ``v_hat`` is the sample variance of ``samples`` (using the
    unbiased estimator with denominator ``n - 1``).
    """
    samples = np.asarray(samples, dtype=float)
    n = samples.shape[0]
    if n < 2:
        raise ValueError("Empirical Bernstein requires n >= 2")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if b_range <= 0:
        raise ValueError("b_range must be positive")

    v_hat = float(samples.var(ddof=1))
    log_term = math.log(2.0 / delta)
    return math.sqrt(2.0 * v_hat * log_term / n) + 7.0 * b_range * log_term / (3.0 * (n - 1))


def clopper_pearson_interval(k: int, n: int, alpha: float) -> Tuple[float, float]:
    """Two-sided Clopper-Pearson exact confidence interval for a binomial proportion.

    For ``k`` successes out of ``n`` trials at level ``1 - alpha``, returns
    ``(lower, upper)`` such that the coverage is at least ``1 - alpha``.
    Uses the Beta-distribution form (no continuity hacks), which gives
    exact intervals for any ``n``.

    Edge cases ``k = 0`` and ``k = n`` are handled to keep the bounds in
    ``[0, 1]``.
    """
    if not 0 <= k <= n:
        raise ValueError("k must satisfy 0 <= k <= n")
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    if k == 0:
        lower = 0.0
    else:
        lower = float(beta.ppf(alpha / 2.0, k, n - k + 1))
    if k == n:
        upper = 1.0
    else:
        upper = float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lower, upper


def binomial_lower_bound(k: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson lower bound on a binomial proportion.

    Used by the audit verifier: given ``k`` successful audits out of ``n``
    samples, returns the largest ``p_lo`` such that
    ``P(Bin(n, p_lo) >= k) <= alpha``. Equivalently, the audit-verified
    success rate is at least ``p_lo`` with confidence ``1 - alpha``.
    """
    if not 0 <= k <= n:
        raise ValueError("k must satisfy 0 <= k <= n")
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if k == 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))
