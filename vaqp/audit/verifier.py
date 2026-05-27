"""model-agreement sample audit for VAQP estimators (`the VAQP paper` §C3).

The audit verifies, on a small random sub-sample of the data already
processed by the cheap LLM, whether an oracle (stronger / slower model)
agrees with the cheap LLM's labels. From the audit's binomial outcome we
compute a Clopper-Pearson lower bound on the per-call agreement rate. If
that lower bound stays above the user-supplied ``min_agreement_lower``
threshold, the statistical CI returned by the estimator is *retained*;
otherwise the estimator's caller should treat the result as ``UNSAFE`` and
fall back to full execution (or widen the CI by a documented amount).

This turns model mismatch into an explicit operational signal rather than a
silent statistical failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence

import numpy as np

from vaqp.bounds import binomial_lower_bound
from vaqp.llm.interface import LLMClient


class AuditVerdict(str, Enum):
    SAFE = "safe"
    UNSAFE = "unsafe"


@dataclass(frozen=True)
class AuditConfig:
    """Configuration of a sample audit.

    Attributes
    ----------
    audit_fraction
        Fraction of the original sample that is re-evaluated by the oracle.
        Must lie in ``(0, 1]``.
    min_agreement_lower
        The audit returns ``SAFE`` iff the Clopper-Pearson lower bound on
        the agreement rate is at least this value.
    audit_alpha
        Confidence level used for the CP lower bound. Default 0.05.
    """

    audit_fraction: float = 0.1
    min_agreement_lower: float = 0.9
    audit_alpha: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.audit_fraction <= 1.0:
            raise ValueError("audit_fraction must be in (0, 1]")
        if not 0.0 <= self.min_agreement_lower <= 1.0:
            raise ValueError("min_agreement_lower must be in [0, 1]")
        if not 0.0 < self.audit_alpha < 1.0:
            raise ValueError("audit_alpha must be in (0, 1)")


@dataclass(frozen=True)
class AuditReport:
    """Outcome of a sample audit run."""

    n_audited: int
    n_agreements: int
    agreement_rate: float
    agreement_lower: float
    verdict: AuditVerdict
    config: AuditConfig
    disagreements: List[int]  # indices into the audited sub-sample


def run_audit(
    sampled_docs: Sequence[str],
    sampled_labels: Sequence[int],
    predicate: str,
    oracle: LLMClient,
    config: AuditConfig,
    rng: Optional[np.random.Generator] = None,
) -> AuditReport:
    """Execute a sample audit and return an :class:`AuditReport`.

    The audit re-evaluates ``audit_fraction`` of ``sampled_docs`` with the
    ``oracle`` and compares against ``sampled_labels``. The
    ``agreement_lower`` field is a one-sided ``1 - audit_alpha`` lower
    bound on the per-call agreement rate. The verdict is ``SAFE`` iff that
    lower bound exceeds ``config.min_agreement_lower``.

    The agreement rate is interpreted as a *post-hoc deterministic floor*
    on the cheap LLM's quality: it does not modify the statistical CI but
    licenses the caller to trust it. If the verdict is ``UNSAFE``, the
    caller should widen the CI or fall back to full execution.
    """
    if len(sampled_docs) != len(sampled_labels):
        raise ValueError("sampled_docs and sampled_labels must align")
    if len(sampled_docs) == 0:
        raise ValueError("nothing to audit")

    rng = rng if rng is not None else np.random.default_rng()
    n_total = len(sampled_docs)
    n_audit = max(1, int(round(config.audit_fraction * n_total)))
    audit_idx = rng.choice(n_total, size=n_audit, replace=False)

    n_agreements = 0
    disagreements: List[int] = []
    for k in audit_idx:
        oracle_label = bool(oracle.filter(predicate, sampled_docs[int(k)]).label)
        cheap_label = bool(sampled_labels[int(k)])
        if oracle_label == cheap_label:
            n_agreements += 1
        else:
            disagreements.append(int(k))

    agreement_rate = n_agreements / n_audit
    agreement_lower = binomial_lower_bound(
        k=n_agreements,
        n=n_audit,
        alpha=config.audit_alpha,
    )
    verdict = (
        AuditVerdict.SAFE
        if agreement_lower >= config.min_agreement_lower
        else AuditVerdict.UNSAFE
    )

    return AuditReport(
        n_audited=n_audit,
        n_agreements=n_agreements,
        agreement_rate=agreement_rate,
        agreement_lower=agreement_lower,
        verdict=verdict,
        config=config,
        disagreements=disagreements,
    )
