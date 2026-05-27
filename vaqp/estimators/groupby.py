"""SEM_GROUPBY: counts per class with simultaneous CIs (M2).

Stable aggregation #1. Given

* a population of ``N`` documents,
* a categorical predicate that maps each document to one of ``K`` classes,
* and a budget ``n`` of LLM calls,

``vaqp_groupby`` returns

* the per-class count estimate ``c_k`` (scaled to the population), and
* a *simultaneous* confidence interval for every class such that, with
  probability at least ``confidence``, every true class count is contained
  in its corresponding interval.

We obtain the joint guarantee by Bonferroni: each class CI is computed at
``confidence + (1 - confidence)/K = 1 - alpha/K``, where ``K`` is the
number of classes. This yields a clean, prompt-free bound that the §C2
proofs already cover. Tighter bounds (Goodman 1965, Sison-Glaz 1995) are
strictly better and could replace the Bonferroni step without touching the
estimator surface; we leave that as future work.

Like ``vaqp_count``, the estimator optionally accepts an oracle and an
``AuditConfig``. When an audit is run we publish a *bias-corrected*
oracle interval per class using the universal §C3 inflation
``N (1 - p_L)`` with ``p_L`` = audit's lower bound on per-call class
agreement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from vaqp.audit.verifier import AuditConfig, AuditReport, AuditVerdict, run_audit
from vaqp.estimators.base import BoundMethod
from vaqp.estimators.count import _proportion_ci
from vaqp.llm.interface import LLMClient


@dataclass(frozen=True)
class GroupByEstimate:
    """Result of :func:`vaqp_groupby`.

    Attributes
    ----------
    counts
        Point estimate per class, scaled to the population. Sums to ``N``
        (modulo rounding; the estimator does not round).
    ci
        ``{class_name: (low, high)}`` with **simultaneous** coverage at
        ``confidence``: with probability ≥ ``confidence``, every true class
        count lies in its CI.
    confidence
        Joint nominal confidence level of ``ci``.
    n_samples
        Number of LLM evaluations consumed.
    n_population
        Total number of rows in the population.
    bound_method
        Per-class CI rule (``BoundMethod``). The Bonferroni split is
        applied internally on top of this rule.
    audit_report
        Optional audit report, when ``oracle`` and ``audit_config`` are
        provided. The audit measures *per-call class agreement* between
        cheap and oracle on a sub-sample of the drawn batch.
    oracle_ci
        Optional bias-corrected per-class CI for the oracle's class counts
        (analogous to :class:`vaqp.estimators.AggregateEstimate.oracle_ci`).
    oracle_confidence
        Joint nominal confidence of ``oracle_ci``.
    """

    counts: Dict[str, float]
    ci: Dict[str, Tuple[float, float]]
    confidence: float
    n_samples: int
    n_population: int
    bound_method: BoundMethod
    audit_report: Optional[AuditReport] = None
    oracle_ci: Optional[Dict[str, Tuple[float, float]]] = None
    oracle_confidence: Optional[float] = None

    @property
    def classes(self) -> List[str]:
        return list(self.counts.keys())

    def covers(self, true_counts: Dict[str, float]) -> bool:
        """Whether every per-class CI covers the corresponding ``true_counts``.

        Used by simultaneous-coverage experiments. Classes missing from
        ``true_counts`` are treated as truth=0 for safety.
        """
        for cls, (low, high) in self.ci.items():
            t = float(true_counts.get(cls, 0.0))
            if not (low <= t <= high):
                return False
        return True

    def oracle_covers(self, true_counts: Dict[str, float]) -> bool:
        """Whether every bias-corrected oracle CI covers ``true_counts``."""
        if self.oracle_ci is None:
            return False
        for cls, (low, high) in self.oracle_ci.items():
            t = float(true_counts.get(cls, 0.0))
            if not (low <= t <= high):
                return False
        return True


def vaqp_groupby(
    *,
    population: Sequence[str],
    predicate: str,
    classes: Sequence[str],
    llm: LLMClient,
    sample_size: int,
    confidence: float = 0.95,
    bound_method: BoundMethod = BoundMethod.EMPIRICAL_BERNSTEIN,
    rng: Optional[np.random.Generator] = None,
    oracle: Optional[LLMClient] = None,
    audit_config: Optional[AuditConfig] = None,
) -> GroupByEstimate:
    """Estimate the count of documents in each class with simultaneous CIs.

    Parameters mirror :func:`vaqp_count`. ``classes`` is the closed set of
    labels the LLM may return; values outside this set are treated as a
    parse failure and ignored when building the multinomial estimator.

    The Bonferroni split is performed inside this function: each per-class
    CI is computed at confidence ``1 - (1 - confidence)/K``, so the joint
    coverage is at least ``confidence``.
    """
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if not (0 < confidence < 1):
        raise ValueError("confidence must lie in (0, 1)")
    if not classes:
        raise ValueError("classes must be a non-empty sequence")
    if len(set(classes)) != len(classes):
        raise ValueError("classes must contain no duplicates")
    if oracle is None and audit_config is not None:
        raise ValueError("audit_config provided but oracle is None")

    rng = rng if rng is not None else np.random.default_rng()
    n_pop = len(population)
    if n_pop == 0:
        raise ValueError("population must be non-empty")

    sample_size = min(sample_size, n_pop)
    sample_idx = rng.choice(n_pop, size=sample_size, replace=False)
    sampled_docs = [population[int(i)] for i in sample_idx]

    # Run cheap LLM on the sample.
    classes_list = list(classes)
    cheap_labels: List[str] = []
    for doc in sampled_docs:
        resp = llm.classify(predicate, doc, classes_list)
        cheap_labels.append(str(resp.label))

    K = len(classes_list)
    # Per-class CIs at confidence 1 - alpha / K (Bonferroni).
    alpha = 1.0 - confidence
    per_class_confidence = 1.0 - alpha / K
    per_class_delta = alpha / K

    counts: Dict[str, float] = {}
    ci: Dict[str, Tuple[float, float]] = {}
    for cls in classes_list:
        indicator = np.array(
            [1.0 if lbl == cls else 0.0 for lbl in cheap_labels],
            dtype=float,
        )
        p_hat, p_low, p_high = _proportion_ci(
            indicator, per_class_delta, bound_method, n_population=n_pop
        )
        counts[cls] = p_hat * n_pop
        ci[cls] = (p_low * n_pop, p_high * n_pop)

    # ----------------------- audit + bias correction -----------------------
    audit_report: Optional[AuditReport] = None
    oracle_ci: Optional[Dict[str, Tuple[float, float]]] = None
    oracle_confidence: Optional[float] = None
    if audit_config is not None:
        # The audit sub-samples the drawn batch and queries the oracle on
        # those documents; the verdict is based on equality of the (string)
        # class labels.
        audit_report = _classify_audit(
            sampled_docs=sampled_docs,
            cheap_labels=cheap_labels,
            predicate=predicate,
            classes=classes_list,
            oracle=oracle,  # type: ignore[arg-type]
            config=audit_config,
            rng=rng,
        )

        bias = float(n_pop) * (1.0 - audit_report.agreement_lower)
        bias = max(0.0, bias)
        oracle_ci = {}
        for cls, (low, high) in ci.items():
            o_low = max(0.0, low - bias)
            o_high = min(float(n_pop), high + bias)
            oracle_ci[cls] = (o_low, o_high)
        oracle_confidence = max(0.0, confidence - audit_config.audit_alpha)

    return GroupByEstimate(
        counts=counts,
        ci=ci,
        confidence=confidence,
        n_samples=sample_size,
        n_population=n_pop,
        bound_method=bound_method,
        audit_report=audit_report,
        oracle_ci=oracle_ci,
        oracle_confidence=oracle_confidence,
    )


def _classify_audit(
    *,
    sampled_docs: Sequence[str],
    cheap_labels: Sequence[str],
    predicate: str,
    classes: Sequence[str],
    oracle: LLMClient,
    config: AuditConfig,
    rng: np.random.Generator,
) -> AuditReport:
    """Per-call class-agreement audit.

    The cheap LLM has already labelled the full sample; we re-query the
    oracle on a sub-sample and count exact string equality of the class
    labels. Returns the same :class:`AuditReport` as the filter audit so
    downstream §C3 logic (the bias-corrected oracle CI) is identical.
    """
    from vaqp.bounds import binomial_lower_bound

    n_sample = len(sampled_docs)
    n_audit = max(1, int(round(config.audit_fraction * n_sample)))
    n_audit = min(n_audit, n_sample)
    audit_idx = rng.choice(n_sample, size=n_audit, replace=False)

    n_agree = 0
    disagreements: List[int] = []
    classes_list = list(classes)
    for j in audit_idx:
        doc = sampled_docs[int(j)]
        cheap = cheap_labels[int(j)]
        oracle_resp = oracle.classify(predicate, doc, classes_list)
        if str(oracle_resp.label) == cheap:
            n_agree += 1
        else:
            disagreements.append(int(j))

    agreement_rate = n_agree / n_audit
    lower = binomial_lower_bound(k=n_agree, n=n_audit, alpha=config.audit_alpha)
    verdict = (
        AuditVerdict.SAFE
        if lower >= config.min_agreement_lower
        else AuditVerdict.UNSAFE
    )
    return AuditReport(
        n_audited=n_audit,
        n_agreements=n_agree,
        agreement_rate=agreement_rate,
        agreement_lower=lower,
        verdict=verdict,
        config=config,
        disagreements=disagreements,
    )
