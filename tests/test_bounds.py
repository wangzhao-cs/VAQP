"""Unit tests for the concentration-inequality module."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vaqp.bounds import (
    binomial_lower_bound,
    clopper_pearson_interval,
    empirical_bernstein_radius,
    hoeffding_radius,
)


# ---------------------------------------------------------------------------
# Hoeffding
# ---------------------------------------------------------------------------


def test_hoeffding_matches_closed_form():
    n, delta = 100, 0.05
    expected = math.sqrt(math.log(2.0 / delta) / (2.0 * n))
    assert hoeffding_radius(n, delta) == pytest.approx(expected, rel=1e-12)


def test_hoeffding_decreases_in_n():
    radii = [hoeffding_radius(n, 0.05) for n in (10, 100, 1000, 10_000)]
    assert all(a > b for a, b in zip(radii, radii[1:]))


def test_hoeffding_grows_with_b_range():
    base = hoeffding_radius(100, 0.05, b_range=1.0)
    big = hoeffding_radius(100, 0.05, b_range=5.0)
    assert big == pytest.approx(5.0 * base, rel=1e-12)


def test_hoeffding_validates_args():
    with pytest.raises(ValueError):
        hoeffding_radius(0, 0.05)
    with pytest.raises(ValueError):
        hoeffding_radius(100, 0.0)
    with pytest.raises(ValueError):
        hoeffding_radius(100, 1.0)
    with pytest.raises(ValueError):
        hoeffding_radius(100, 0.05, b_range=0)


# ---------------------------------------------------------------------------
# Empirical Bernstein
# ---------------------------------------------------------------------------


def test_empirical_bernstein_zero_variance_is_small():
    """Constant samples => variance term vanishes, only deterministic tail remains."""
    samples = np.zeros(500)
    eps = empirical_bernstein_radius(samples, delta=0.05)
    # The deterministic term is 7 * log(2/delta) / (3 * (n-1)).
    expected = 7.0 * math.log(2.0 / 0.05) / (3.0 * 499)
    assert eps == pytest.approx(expected, rel=1e-12)


def test_empirical_bernstein_tighter_than_hoeffding_for_small_p():
    rng = np.random.default_rng(0)
    samples = (rng.random(2000) < 0.05).astype(float)
    eb = empirical_bernstein_radius(samples, delta=0.05)
    h = hoeffding_radius(samples.size, delta=0.05)
    # For small p the variance is roughly p(1-p) << 1/4, so EB should win.
    assert eb < h


def test_empirical_bernstein_requires_two_samples():
    with pytest.raises(ValueError):
        empirical_bernstein_radius(np.array([0.0]), delta=0.05)


# ---------------------------------------------------------------------------
# Clopper-Pearson
# ---------------------------------------------------------------------------


def test_clopper_pearson_extreme_zero_successes():
    lo, hi = clopper_pearson_interval(k=0, n=20, alpha=0.05)
    assert lo == 0.0
    assert 0.0 < hi < 1.0


def test_clopper_pearson_extreme_full_successes():
    lo, hi = clopper_pearson_interval(k=20, n=20, alpha=0.05)
    assert hi == 1.0
    assert 0.0 < lo < 1.0


def test_clopper_pearson_balanced():
    lo, hi = clopper_pearson_interval(k=50, n=100, alpha=0.05)
    assert lo < 0.5 < hi
    # Symmetric for k = n/2 by construction.
    assert hi - 0.5 == pytest.approx(0.5 - lo, rel=1e-3)


# ---------------------------------------------------------------------------
# Binomial one-sided lower bound (used by the audit)
# ---------------------------------------------------------------------------


def test_binomial_lower_bound_zero_agreements():
    assert binomial_lower_bound(0, 50, 0.05) == 0.0


def test_binomial_lower_bound_full_agreements():
    lb = binomial_lower_bound(50, 50, 0.05)
    # For 50/50 successes we should get a fairly tight lower bound.
    assert lb > 0.9
    assert lb < 1.0


def test_binomial_lower_bound_above_two_sided_lower():
    """One-sided alpha lower bound is *above* the two-sided alpha lower bound.

    Two-sided splits alpha into alpha/2 per tail, so its lower quantile is
    the alpha/2 quantile of Beta(k, n-k+1). The one-sided lower bound uses
    the alpha quantile of the same distribution, which is larger because
    beta.ppf is monotonically increasing in its first argument.
    """
    one_sided = binomial_lower_bound(40, 50, 0.05)
    two_sided_lo, _ = clopper_pearson_interval(40, 50, 0.05)
    assert one_sided >= two_sided_lo - 1e-9
