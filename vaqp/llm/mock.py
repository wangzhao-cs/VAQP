"""Mock LLM clients for local development and coverage experiments.

For M1+ we need a deterministic, side-effect-free oracle so we can:
1. Compute exact ground-truth aggregates over the full dataset.
2. Run thousands of independent sampling trials cheaply.
3. Inject controlled label noise to study how robust the bounds are.

Real OpenAI / vLLM backends share the same interface but live in
``vaqp.llm.openai_client``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from vaqp.llm.interface import LLMClient, LLMResponse


@dataclass
class MockLLMClient:
    """Deterministic mock LLM client.

    Wraps three optional pure Python labelling functions so unit tests have
    full control over ground truth. The same input always returns the same
    label.

    Parameters
    ----------
    label_fn
        Boolean predicate used by ``filter`` (SEM_FILTER).
    classify_fn
        Optional ``(predicate, document, classes) -> str``. Defaults to
        returning the first class.
    score_fn
        Optional ``(predicate, document) -> float``. Defaults to ``0.0``.
    """

    label_fn: Callable[[str, str], bool]
    classify_fn: Optional[Callable[[str, str, Sequence[str]], str]] = None
    score_fn: Optional[Callable[[str, str], float]] = None
    cost_per_call: float = 0.0
    n_calls: int = field(default=0, init=False)

    def filter(self, predicate: str, document: str) -> LLMResponse:
        label = bool(self.label_fn(predicate, document))
        self.n_calls += 1
        return LLMResponse(
            label=label,
            raw="true" if label else "false",
            cost_usd=self.cost_per_call,
        )

    def classify(
        self, predicate: str, document: str, classes: Sequence[str]
    ) -> LLMResponse:
        if self.classify_fn is not None:
            label = str(self.classify_fn(predicate, document, classes))
        else:
            label = str(classes[0])
        if label not in classes:
            raise ValueError(
                f"classify_fn returned {label!r}, not in classes {list(classes)!r}"
            )
        self.n_calls += 1
        return LLMResponse(label=label, raw=label, cost_usd=self.cost_per_call)

    def score(self, predicate: str, document: str) -> LLMResponse:
        if self.score_fn is not None:
            value = float(self.score_fn(predicate, document))
        else:
            value = 0.0
        value = float(np.clip(value, 0.0, 1.0))
        self.n_calls += 1
        return LLMResponse(label=value, raw=f"{value:.3f}", cost_usd=self.cost_per_call)


@dataclass
class NoisyMockLLMClient:
    """Mock LLM with i.i.d. label-flip noise.

    Used to evaluate how the audit verifier reacts when the per-call LLM
    error rate exceeds the safety threshold. The flip is sampled fresh each
    call (so calling the same input twice may give different answers) which
    matches the assumption used by the audit's binomial bound.

    Parameters
    ----------
    label_fn
        Ground-truth labelling function.
    flip_prob
        Probability of returning the wrong label on each call.
    rng
        Numpy random generator. Pass a seeded one for reproducibility.
    """

    label_fn: Callable[[str, str], bool]
    flip_prob: float = 0.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    cost_per_call: float = 0.0
    n_calls: int = field(default=0, init=False)

    def filter(self, predicate: str, document: str) -> LLMResponse:
        truth = bool(self.label_fn(predicate, document))
        if self.flip_prob > 0 and self.rng.random() < self.flip_prob:
            label = not truth
        else:
            label = truth
        self.n_calls += 1
        return LLMResponse(
            label=label,
            raw="true" if label else "false",
            cost_usd=self.cost_per_call,
        )

    # Classify / score are intentionally not noised in M2; if a downstream
    # estimator wants noisy classification it should compose this client
    # with its own injection layer.
    def classify(
        self, predicate: str, document: str, classes: Sequence[str]
    ) -> LLMResponse:
        raise NotImplementedError(
            "NoisyMockLLMClient only models filter-style noise"
        )

    def score(self, predicate: str, document: str) -> LLMResponse:
        raise NotImplementedError(
            "NoisyMockLLMClient only models filter-style noise"
        )
