"""Common types shared by all VAQP estimators."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class BoundMethod(str, Enum):
    """Which concentration inequality to use for the CI radius."""

    HOEFFDING = "hoeffding"
    EMPIRICAL_BERNSTEIN = "empirical_bernstein"
    CLOPPER_PEARSON = "clopper_pearson"


@dataclass(frozen=True)
class AggregateEstimate:
    """Standardized result of any VAQP aggregate estimator.

    Attributes
    ----------
    point
        Point estimate of the aggregate (in the natural unit of the query,
        e.g. a count rather than a proportion).
    ci
        Two-sided confidence interval for the **cheap LLM's** statistical
        functional (the per-call selection rate scaled to the population).
        This is what §C1 Theorem 1 directly proves; ``confidence`` is the
        nominal coverage probability of this interval.
    confidence
        Nominal confidence (e.g. 0.95) of ``ci``.
    n_samples
        Number of LLM-evaluated samples that produced the estimate.
    n_population
        Total population size (e.g. number of rows in the table).
    bound_method
        Which inequality produced ``ci``.
    audit_report
        Optional :class:`AuditReport` from the C3 verifier; ``None`` if no
        audit was performed.
    oracle_ci
        Optional **bias-corrected** confidence interval for the *oracle's*
        full-data count, derived by combining ``ci`` with the audit's
        Clopper-Pearson lower bound on the per-call agreement rate via the
        union bound. ``None`` if no audit was run. Has nominal coverage
        ``confidence + audit_alpha - 1`` (i.e. ``1 - alpha_stat -
        alpha_audit``); see :attr:`oracle_confidence`.
    oracle_confidence
        Nominal coverage probability of ``oracle_ci``. Only populated when
        ``oracle_ci`` is.
    """

    point: float
    ci: Tuple[float, float]
    confidence: float
    n_samples: int
    n_population: int
    bound_method: BoundMethod
    audit_report: Optional["AuditReport"] = None  # type: ignore[name-defined]
    oracle_ci: Optional[Tuple[float, float]] = None
    oracle_confidence: Optional[float] = None

    @property
    def ci_width(self) -> float:
        return self.ci[1] - self.ci[0]

    @property
    def oracle_ci_width(self) -> Optional[float]:
        if self.oracle_ci is None:
            return None
        return self.oracle_ci[1] - self.oracle_ci[0]

    def covers(self, true_value: float) -> bool:
        """Whether the (cheap) CI covers ``true_value``."""
        return self.ci[0] <= true_value <= self.ci[1]

    def oracle_covers(self, true_value: float) -> bool:
        """Whether the bias-corrected oracle CI covers ``true_value``.

        Returns ``False`` if no oracle CI is available (i.e. no audit was
        run). Callers that want a tri-state should test ``oracle_ci is
        None`` separately.
        """
        if self.oracle_ci is None:
            return False
        return self.oracle_ci[0] <= true_value <= self.oracle_ci[1]
