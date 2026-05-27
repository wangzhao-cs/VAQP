"""S1.6 Sanity check: 3 datasets × 4 LLMs — one call each.

Verifies that every (dataset, LLM) combination can produce a valid
LLM response through the OpenAI gateway with disk caching.

Run::

    python -m experiments.s1_sanity_check

Expected output: 12 PASS lines (3 datasets × 4 models), total cost < $0.01.
"""

from __future__ import annotations

import time
from pathlib import Path

from vaqp.data import (
    load_amazon_filter,
    load_fever_filter,
    load_trec_covid_topk,
)
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key


CHEAP_MODELS = [
    "gpt-4o-mini",
    "deepseek-chat",
    "qwen-plus",
    "glm-4-flash",
]

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


def main() -> None:
    api_key = load_api_key(path=APIKEY_FILE)

    # Load one small sample from each dataset.
    fever_wl = load_fever_filter(n_documents=5, split="valid", seed=0)
    amazon_wl = load_amazon_filter(n_documents=5, seed=0)
    trec_wl = load_trec_covid_topk(query_id="1")

    datasets = {
        "FEVER(filter)": (fever_wl.predicate, fever_wl.documents[0], "filter"),
        "Amazon(filter)": (amazon_wl.predicate, amazon_wl.documents[0], "filter"),
        "TREC-COVID(score)": (trec_wl.predicate, trec_wl.documents[0][:500], "score"),
    }

    total_cost = 0.0
    n_pass = 0
    n_fail = 0

    for model in CHEAP_MODELS:
        inner = OpenAIClient(api_key=api_key, model=model, request_timeout_s=30.0)
        client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

        for ds_name, (predicate, doc, op_type) in datasets.items():
            t0 = time.perf_counter()
            try:
                if op_type == "filter":
                    resp = client.filter(predicate, doc)
                    label = bool(resp.label)
                    label_str = str(label)
                elif op_type == "score":
                    resp = client.score(predicate, doc)
                    label_str = f"{float(resp.label):.3f}"
                else:
                    raise ValueError(f"unknown op_type: {op_type}")
                elapsed = time.perf_counter() - t0
                total_cost += resp.cost_usd
                print(
                    f"  PASS  {model:<30} {ds_name:<20} "
                    f"label={label_str:<8} cost=${resp.cost_usd:.5f}  "
                    f"{elapsed:.2f}s"
                )
                n_pass += 1
            except Exception as e:
                elapsed = time.perf_counter() - t0
                print(
                    f"  FAIL  {model:<30} {ds_name:<20} "
                    f"error={type(e).__name__}: {str(e)[:80]}  {elapsed:.2f}s"
                )
                n_fail += 1

        client.close()

    print(f"\n=== Summary: {n_pass} PASS, {n_fail} FAIL, total cost ${total_cost:.5f} ===")


if __name__ == "__main__":
    main()
