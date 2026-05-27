"""Read-through cache wrapper for any `LLMClient`.

Once a real LLM (OpenAI, vLLM) is plugged in this becomes essential because
coverage experiments call the same `(predicate, document)` pair many times
across trials. For M1 with mock clients the cache is mostly useful for
keeping `n_calls` honest.

The cache namespaces on the operator type (filter / classify / score) so
the same ``(predicate, document)`` pair can be evaluated under different
operators without collisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

from vaqp.llm.interface import LLMClient, LLMResponse


@dataclass
class CachedLLMClient:
    """Wraps an `LLMClient` with an in-memory cache."""

    inner: LLMClient
    _store: Dict[Tuple[str, ...], LLMResponse] = field(default_factory=dict, init=False)
    n_hits: int = field(default=0, init=False)
    n_misses: int = field(default=0, init=False)

    def _get_or_call(
        self, key: Tuple[str, ...], call_fn
    ) -> LLMResponse:
        cached = self._store.get(key)
        if cached is not None:
            self.n_hits += 1
            return cached
        resp = call_fn()
        self._store[key] = resp
        self.n_misses += 1
        return resp

    def filter(self, predicate: str, document: str) -> LLMResponse:
        return self._get_or_call(
            ("filter", predicate, document),
            lambda: self.inner.filter(predicate, document),
        )

    def classify(
        self, predicate: str, document: str, classes: Sequence[str]
    ) -> LLMResponse:
        # classes ordering must be part of the key (different label sets
        # produce different distributions even with the same model).
        classes_key = "|".join(classes)
        return self._get_or_call(
            ("classify", predicate, document, classes_key),
            lambda: self.inner.classify(predicate, document, classes),
        )

    def score(self, predicate: str, document: str) -> LLMResponse:
        return self._get_or_call(
            ("score", predicate, document),
            lambda: self.inner.score(predicate, document),
        )

    @property
    def size(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        self._store.clear()
        self.n_hits = 0
        self.n_misses = 0
