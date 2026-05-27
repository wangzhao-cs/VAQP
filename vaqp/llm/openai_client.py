"""OpenAI-compatible client for the OpenAI gateway (https://www.openai_client.cn).

OpenAI exposes the standard OpenAI Chat Completions API but multiplexes many
upstream models (``gpt-4o``, ``gpt-4o-mini``, ``deepseek-chat``, ...) behind
one key and one base URL. We talk to it directly with ``requests`` so that

* there is no dependency on a specific ``openai`` package version,
* retry / timeout / cost-tracking behaviour is fully visible to the caller,
* the prompt template is simple enough to copy-paste into the paper.

The client supports three predicate-oriented operators:

* ``filter`` — SEM_FILTER, ``label`` is a ``bool``.
* ``classify`` — SEM_GROUPBY, ``label`` is a string drawn from a fixed set
  of classes.
* ``score`` — SEM_TOPK, ``label`` is a ``float`` in ``[0, 1]``.

Reproducibility is enforced by ``temperature=0`` and a tight ``max_tokens``
cap appropriate for each operator. Per-call cost is computed from the
published OpenAI prices for the requested model.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import requests

from vaqp.llm.interface import LLMResponse


# ---------------------------------------------------------------------------
# Pricing (USD per 1M tokens). Conservative public list; OpenAI may apply a
# small markup but the order of magnitude is right and the relative cost
# between cheap and oracle is what the paper's cost table cares about.
# ---------------------------------------------------------------------------
_PRICES_USD_PER_M_TOKENS: Dict[str, Dict[str, float]] = {
    # OpenAI
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-2024-08-06": {"input": 2.50, "output": 10.00},
    # Anthropic (via OpenAI gateway)
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    # DeepSeek (via OpenAI gateway)
    "deepseek-chat": {"input": 0.14, "output": 0.28},
    "deepseek-v3": {"input": 0.14, "output": 0.28},
    # Qwen (via OpenAI gateway)
    "qwen-plus": {"input": 0.80, "output": 2.00},
    "qwen-turbo": {"input": 0.30, "output": 0.60},
    # Zhipu GLM (via OpenAI gateway)
    "glm-4-flash": {"input": 0.10, "output": 0.10},
    # Legacy / extra
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "deepseek-reasoner": {"input": 0.55, "output": 2.19},
}


# ---------------------------------------------------------------------------
# Prompt template — kept deliberately short so input-token cost stays close
# to the document length itself. The system message asks for a single token
# answer; the user message attaches the document.
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = (
    "You are a precise binary classifier. Read a document and a predicate, "
    "then decide whether the document satisfies the predicate. "
    'Respond with exactly one lowercase word: "true" or "false". '
    "Do not add explanations, punctuation, or any other text."
)
_USER_PROMPT_TEMPLATE = (
    "Predicate: {predicate}\n"
    "Document: {document}\n"
    "Does the document satisfy the predicate?"
)


_POSITIVE_TOKENS = {"true", "yes", "1", "y", "t"}
_NEGATIVE_TOKENS = {"false", "no", "0", "n", "f"}


def _parse_label(raw: str) -> tuple[bool, bool]:
    """Parse the model's text answer into a bool.

    Returns ``(label, parse_ok)``. If the answer is unparseable we default to
    ``False`` and signal ``parse_ok=False`` so the caller can keep statistics
    on parse failures.
    """
    if not raw:
        return False, False
    head = raw.strip().lower().split()
    if not head:
        return False, False
    token = head[0].rstrip(".,!?:;\"')")
    if token in _POSITIVE_TOKENS:
        return True, True
    if token in _NEGATIVE_TOKENS:
        return False, True
    # Last-ditch substring check (e.g. "true.\n").
    if "true" in token:
        return True, True
    if "false" in token:
        return False, True
    return False, False


def _parse_class(raw: str, classes: Sequence[str]) -> Optional[str]:
    """Pick the class label that best matches the model's response.

    Strategy:
    1. Lower-case the response and the class strings.
    2. Look for an exact match on a stripped first token.
    3. Fall back to a substring search over the full response.
    Returns ``None`` if no class can be matched.
    """
    if not raw:
        return None
    stripped = raw.strip().strip("\"'`.,!?:;")
    lower = stripped.lower()
    classes_lower = [c.lower() for c in classes]

    # Exact match on first token / full string.
    if lower in classes_lower:
        return classes[classes_lower.index(lower)]
    first = lower.split()[0].strip("\"'`.,!?:;") if lower.split() else ""
    if first in classes_lower:
        return classes[classes_lower.index(first)]

    # Substring search; prefer longer class names to avoid prefix collisions
    # ("positive" preferred over "pos").
    for cls, cls_l in sorted(
        zip(classes, classes_lower), key=lambda x: -len(x[1])
    ):
        if cls_l in lower:
            return cls
    return None


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _parse_score(raw: str) -> Optional[float]:
    """Extract the first numeric token in ``raw`` and clip it to ``[0, 1]``.

    Returns ``None`` if no number is present.
    """
    if not raw:
        return None
    m = _NUMBER_RE.search(raw)
    if m is None:
        return None
    try:
        value = float(m.group(0))
    except ValueError:
        return None
    if value != value:  # NaN
        return None
    return max(0.0, min(1.0, value))


def load_api_key(path: str | Path = "apikey", env_var: str = "OpenAI_API_KEY") -> str:
    """Resolve the OpenAI key from an env var or a one-line file.

    The env var wins when both are set. The file is expected to contain the
    key on the *first* line (everything after that — e.g. the docs the user
    pasted in — is ignored).
    """
    key = os.environ.get(env_var)
    if key:
        return key.strip()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"No API key found in env {env_var} or file {p}; "
            "either set the env var or write your key to the first line of that file."
        )
    first_line = p.read_text().splitlines()[0].strip()
    if not first_line:
        raise ValueError(f"First line of {p} is empty.")
    return first_line


@dataclass
class OpenAIClient:
    """OpenAI-compatible chat-completions client targeted at OpenAI.

    Parameters
    ----------
    api_key
        The OpenAI key. Use :func:`load_api_key` to read it from the user's
        ``apikey`` file rather than embedding it in source code.
    model
        Model name as accepted by OpenAI (e.g. ``gpt-4o-mini``, ``gpt-4o``).
    base_url
        Base URL of the gateway. Defaults to the canonical OpenAI endpoint.
    request_timeout_s
        Per-request HTTP timeout.
    max_retries
        Number of retries on transient errors (5xx, 429, network).
    retry_backoff_s
        Initial back-off in seconds; doubled on each retry.
    """

    api_key: str
    model: str
    base_url: str = "https://www.openai_client.cn/v1"
    request_timeout_s: float = 30.0
    max_retries: int = 5
    retry_backoff_s: float = 1.0

    # Telemetry, not user-configurable.
    n_calls: int = field(default=0, init=False)
    n_parse_failures: int = field(default=0, init=False)
    total_cost_usd: float = field(default=0.0, init=False)
    total_input_tokens: int = field(default=0, init=False)
    total_output_tokens: int = field(default=0, init=False)

    def _post_chat(self, messages: list[dict], max_tokens: int) -> dict:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    data=json.dumps(payload),
                    timeout=self.request_timeout_s,
                )
                if resp.status_code == 200:
                    return resp.json()
                # Retry on rate limits and transient server errors.
                if resp.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
                    raise requests.HTTPError(
                        f"transient {resp.status_code}: {resp.text[:200]}"
                    )
                # Non-transient: surface immediately.
                resp.raise_for_status()
                # Defensive: if raise_for_status() didn't raise, return body.
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                sleep = self.retry_backoff_s * (2**attempt) * (0.5 + random.random())
                time.sleep(sleep)
        raise RuntimeError(
            f"OpenAI request failed after {self.max_retries + 1} attempts: {last_exc}"
        )

    def _compute_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        prices = _PRICES_USD_PER_M_TOKENS.get(self.model)
        if prices is None:
            return 0.0
        return (
            prompt_tokens * prices["input"] / 1_000_000.0
            + completion_tokens * prices["output"] / 1_000_000.0
        )

    def _do_chat(
        self, messages: list[dict], max_tokens: int
    ) -> tuple[str, float, float]:
        """Send a chat request and return ``(raw_text, cost_usd, latency_s)``.

        Updates the per-call telemetry counters as a side effect.
        """
        t0 = time.perf_counter()
        body = self._post_chat(messages, max_tokens=max_tokens)
        latency_s = time.perf_counter() - t0

        raw_text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {}) or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cost = self._compute_cost(prompt_tokens, completion_tokens)

        self.n_calls += 1
        self.total_input_tokens += prompt_tokens
        self.total_output_tokens += completion_tokens
        self.total_cost_usd += cost
        return raw_text, cost, latency_s

    # --------------------------------- filter ---------------------------------

    def filter(self, predicate: str, document: str) -> LLMResponse:
        """Evaluate a SEM_FILTER predicate against ``document``."""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _USER_PROMPT_TEMPLATE.format(
                    predicate=predicate, document=document
                ),
            },
        ]
        raw_text, cost, latency = self._do_chat(messages, max_tokens=4)
        label, parse_ok = _parse_label(raw_text)
        if not parse_ok:
            self.n_parse_failures += 1
        return LLMResponse(label=label, raw=raw_text, cost_usd=cost, latency_s=latency)

    # ------------------------------- classify --------------------------------

    def classify(
        self, predicate: str, document: str, classes: Sequence[str]
    ) -> LLMResponse:
        """Evaluate a SEM_GROUPBY classifier with a fixed label set.

        The model is instructed to output **exactly one** of the supplied
        ``classes``. If the response is unparseable, the first class in the
        list is returned as a deterministic fallback and
        ``n_parse_failures`` is incremented.
        """
        if not classes:
            raise ValueError("classes must be non-empty")
        choices_str = ", ".join(f'"{c}"' for c in classes)
        sys_prompt = (
            "You are a precise classifier. Read the document and the "
            "predicate, then choose exactly one class from the list "
            f"({choices_str}). Respond with the class string only, "
            "no punctuation or extra words."
        )
        user_prompt = (
            f"Predicate: {predicate}\n"
            f"Classes: {choices_str}\n"
            f"Document: {document}\n"
            "Which class best fits?"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        # Most class names are <= 8 tokens; a small budget is enough.
        max_tokens = max(8, max(len(c) for c in classes) + 4)
        raw_text, cost, latency = self._do_chat(messages, max_tokens=max_tokens)
        label = _parse_class(raw_text, classes)
        if label is None:
            self.n_parse_failures += 1
            label = classes[0]
        return LLMResponse(label=label, raw=raw_text, cost_usd=cost, latency_s=latency)

    # --------------------------------- score ---------------------------------

    def score(self, predicate: str, document: str) -> LLMResponse:
        """Evaluate a SEM_TOPK score in ``[0, 1]``.

        The model is asked to return a single floating-point number. We
        clip the parsed value to ``[0, 1]``; on parse failure the score
        defaults to ``0.0``.
        """
        sys_prompt = (
            "You are a precise scoring model. Read the document and the "
            "predicate, then return a single floating-point number "
            "between 0 and 1 (inclusive) that quantifies how strongly "
            "the document matches the predicate. Respond with the number "
            "only, no other text."
        )
        user_prompt = (
            f"Predicate: {predicate}\n"
            f"Document: {document}\n"
            "Score:"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw_text, cost, latency = self._do_chat(messages, max_tokens=8)
        value = _parse_score(raw_text)
        if value is None:
            self.n_parse_failures += 1
            value = 0.0
        return LLMResponse(label=value, raw=raw_text, cost_usd=cost, latency_s=latency)

    # --------------------------- introspection ---------------------------

    def stats(self) -> Dict[str, float | int | str]:
        return {
            "model": self.model,
            "n_calls": self.n_calls,
            "n_parse_failures": self.n_parse_failures,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }
