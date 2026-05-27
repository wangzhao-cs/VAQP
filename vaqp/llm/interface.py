"""Abstract LLM client interface.

VAQP estimators interact with the world through a single small interface so
that mock / OpenAI / vLLM backends are interchangeable. The interface is
predicate-oriented: every call evaluates one (predicate, document) pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class LLMResponse:
    """Response from a single LLM evaluation.

    Attributes
    ----------
    label
        Predicted label. For SEM_FILTER this is bool; for SEM_CLASSIFY it
        is a string (one of the supplied classes); for SEM_SCORE it is a
        float in ``[0, 1]``.
    raw
        The raw (model_specific) output, retained for audit / debugging.
    cost_usd
        Estimated monetary cost of the call, used by budget-aware estimators.
    latency_s
        Wall-clock latency in seconds.
    """

    label: object
    raw: str = ""
    cost_usd: float = 0.0
    latency_s: float = 0.0


class LLMClient(Protocol):
    """Protocol for a predicate-oriented LLM client.

    Implementations include `MockLLMClient` (deterministic, for tests),
    `NoisyMockLLMClient` (controlled error rate, for stress tests) and a
    real OpenAI / vLLM wrapper.

    Methods
    -------
    filter
        SEM_FILTER: returns ``label`` as a ``bool``.
    classify
        SEM_GROUPBY: returns ``label`` as a ``str`` from ``classes``.
    score
        SEM_TOPK: returns ``label`` as a ``float`` in ``[0, 1]``.
    """

    def filter(self, predicate: str, document: str) -> LLMResponse:
        ...

    def classify(
        self, predicate: str, document: str, classes: Sequence[str]
    ) -> LLMResponse:
        ...

    def score(self, predicate: str, document: str) -> LLMResponse:
        ...
