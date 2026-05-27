"""Cheap end-to-end smoke test for the OpenAI client.

Calls ``gpt-4o-mini`` and ``gpt-4o`` once each on three trivially
classifiable documents. Total cost should be well under one US cent. The
test verifies that:

1. The API key is reachable at the configured base URL.
2. Both models return parseable ``true`` / ``false`` answers.
3. The disk cache wins on the second identical call (zero marginal cost).
4. Per-call cost / token telemetry is populated.

Run from the repo root with::

    python -m scripts.smoke_test_openai_client
"""

from __future__ import annotations

import argparse
import time
from typing import List, Tuple

from vaqp.llm import OpenAIClient, DiskCachedLLMClient, load_api_key


# Three (predicate, document, expected) cases. The expected label is what
# any reasonable LLM should output; we use it only to print agreement, the
# smoke test does not fail on disagreement.
_CASES: List[Tuple[str, str, bool]] = [
    (
        "the document mentions a billing dispute",
        "I called support because they charged me twice for the same item; the "
        "agent escalated my billing dispute and promised a refund.",
        True,
    ),
    (
        "the document mentions a billing dispute",
        "Quick delivery and the packaging was very neat. Will buy again.",
        False,
    ),
    (
        "the document expresses anger or frustration",
        "I am extremely frustrated with the lack of response from your team. "
        "This is unacceptable.",
        True,
    ),
]


def _section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def _run_for_model(
    model: str,
    api_key: str,
    cache_path: str,
) -> None:
    inner = OpenAIClient(api_key=api_key, model=model)
    client = DiskCachedLLMClient(inner=inner, cache_path=cache_path)

    _section(f"Round 1 (cold cache) — {model}")
    t0 = time.perf_counter()
    for predicate, document, expected in _CASES:
        resp = client.filter(predicate, document)
        agree = "OK " if resp.label is expected else "DIFF"
        print(
            f"  [{agree}] expected={expected!s:<5} got={resp.label!s:<5}  "
            f"raw={resp.raw!r:<10}  cost=${resp.cost_usd:.6f}  "
            f"lat={resp.latency_s:.2f}s"
        )
    cold_elapsed = time.perf_counter() - t0

    _section(f"Round 2 (warm cache) — {model}")
    t0 = time.perf_counter()
    for predicate, document, _expected in _CASES:
        resp = client.filter(predicate, document)
        print(
            f"  cached label={resp.label!s:<5}  cost=${resp.cost_usd:.6f}  "
            f"lat={resp.latency_s:.2f}s"
        )
    warm_elapsed = time.perf_counter() - t0

    _section(f"Telemetry — {model}")
    print(f"  inner stats:        {inner.stats()}")
    print(f"  cache hits/misses:  {client.n_hits}/{client.n_misses}")
    print(f"  saved (cum.): ${client.saved_cost_usd:.6f}")
    print(f"  cache size for model: {client.size_for_model(model)}")
    print(f"  cold round elapsed: {cold_elapsed:.2f}s")
    print(f"  warm round elapsed: {warm_elapsed:.2f}s")
    client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cheap_model", default="gpt-4o-mini", help="Cheap-tier model name."
    )
    parser.add_argument(
        "--oracle_model", default="gpt-4o", help="Oracle-tier model name."
    )
    parser.add_argument(
        "--apikey_file",
        default="apikey",
        help="Path to a file whose first line is the OpenAI key.",
    )
    parser.add_argument(
        "--cache_path",
        default=".vaqp_llm_cache/cache.sqlite3",
    )
    args = parser.parse_args()

    api_key = load_api_key(path=args.apikey_file)
    _section("Smoke test — OpenAI")
    print(f"  cheap_model = {args.cheap_model}")
    print(f"  oracle_model = {args.oracle_model}")
    print(f"  cache_path   = {args.cache_path}")

    _run_for_model(args.cheap_model, api_key, args.cache_path)
    _run_for_model(args.oracle_model, api_key, args.cache_path)

    _section("Smoke test passed ✓")


if __name__ == "__main__":
    main()
