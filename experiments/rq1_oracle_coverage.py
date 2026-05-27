"""RQ1.4 — §C3 bias-corrected oracle CI coverage on FEVER FILTER.

Uses gpt-4o as oracle to audit cheap LLM predictions. Measures whether
the bias-corrected oracle CI covers the *ground-truth* count (external
human labels), which is the end-to-end system guarantee.

Run::

    python -m experiments.rq1_oracle_coverage
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import load_fever_filter, load_amazon_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CHEAP_MODELS = ["gpt-4o-mini", "deepseek-chat", "qwen-plus", "glm-4-flash"]
ORACLE_MODEL = "gpt-4o"
CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class OracleRow:
    dataset: str
    cheap_model: str
    oracle_model: str
    n_population: int
    sample_size: int
    n_trials: int
    confidence: float
    audit_fraction: float
    gt_count: int
    cheap_full_count: int
    cheap_gt_agreement: float
    algo_coverage: float
    gt_coverage: float
    oracle_ci_coverage: float
    audit_safe_rate: float
    oracle_ci_mean_width: float


def _full_pass_filter(wl, client, desc, max_workers):
    labels = np.zeros(len(wl), dtype=bool)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.filter, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            labels[futures[fut]] = bool(fut.result().label)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ1.4 Oracle CI coverage")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--n_trials", type=int, default=100)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--audit_fraction", type=float, default=0.2)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=CHEAP_MODELS)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "r1_oracle.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)
    audit_cfg = AuditConfig(
        audit_fraction=args.audit_fraction,
        min_agreement_lower=0.80,
        audit_alpha=0.05,
    )

    datasets: Dict[str, LabeledFilterWorkload] = {
        "FEVER": load_fever_filter(n_documents=args.n_documents, split="valid", seed=args.seed),
        "Amazon": load_amazon_filter(n_documents=args.n_documents, seed=args.seed),
    }

    # Oracle client (shared across datasets).
    oracle_inner = OpenAIClient(api_key=api_key, model=ORACLE_MODEL)
    oracle_client = DiskCachedLLMClient(inner=oracle_inner, cache_path=CACHE_PATH)

    rows: List[OracleRow] = []
    t0 = time.perf_counter()

    for ds_name, wl in datasets.items():
        gt_count = wl.true_count
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={len(wl)}  gt_count={gt_count}")

        # Prime oracle cache.
        print(f"  Priming oracle ({ORACLE_MODEL}) ...")
        _full_pass_filter(wl, oracle_client,
                          desc=f"oracle/{ds_name}", max_workers=args.max_workers)

        for model in args.models:
            inner = OpenAIClient(api_key=api_key, model=model)
            client = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

            # Prime cheap cache.
            print(f"\n  [{model}] Priming cheap ...")
            cheap_labels = _full_pass_filter(
                wl, client, desc=f"cheap/{model}", max_workers=args.max_workers)
            cheap_count = int(cheap_labels.sum())
            gt_labels = np.array(wl.ground_truth_labels, dtype=bool)
            agreement = float(np.mean(cheap_labels == gt_labels))
            print(f"    cheap_count={cheap_count}  agreement={agreement:.3f}")

            for n_s in args.sample_sizes:
                if n_s > len(wl):
                    continue
                n_algo = 0
                n_gt = 0
                n_oracle_gt = 0
                n_safe = 0
                oracle_widths: List[float] = []

                for t in range(args.n_trials):
                    rng = np.random.default_rng(
                        args.seed + hash((ds_name, model, n_s, t)) % 100000)
                    est = vaqp_count(
                        population=wl.documents,
                        predicate=wl.predicate,
                        llm=client,
                        sample_size=n_s,
                        confidence=args.confidence,
                        bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
                        rng=rng,
                        oracle=oracle_client,
                        audit_config=audit_cfg,
                    )
                    if est.covers(cheap_count):
                        n_algo += 1
                    if est.covers(gt_count):
                        n_gt += 1
                    if est.oracle_ci is not None:
                        if est.oracle_ci[0] <= gt_count <= est.oracle_ci[1]:
                            n_oracle_gt += 1
                        oracle_widths.append(est.oracle_ci[1] - est.oracle_ci[0])
                    if (est.audit_report is not None
                            and est.audit_report.verdict is AuditVerdict.SAFE):
                        n_safe += 1

                row = OracleRow(
                    dataset=ds_name, cheap_model=model,
                    oracle_model=ORACLE_MODEL,
                    n_population=len(wl), sample_size=n_s,
                    n_trials=args.n_trials, confidence=args.confidence,
                    audit_fraction=args.audit_fraction,
                    gt_count=gt_count, cheap_full_count=cheap_count,
                    cheap_gt_agreement=agreement,
                    algo_coverage=n_algo / args.n_trials,
                    gt_coverage=n_gt / args.n_trials,
                    oracle_ci_coverage=n_oracle_gt / args.n_trials,
                    audit_safe_rate=n_safe / args.n_trials,
                    oracle_ci_mean_width=float(np.mean(oracle_widths))
                        if oracle_widths else float("nan"),
                )
                rows.append(row)
                print(f"    n={n_s:>4}  algo={row.algo_coverage:.3f}  "
                      f"gt={row.gt_coverage:.3f}  "
                      f"oracle_ci={row.oracle_ci_coverage:.3f}  "
                      f"safe={row.audit_safe_rate:.2f}")
            client.close()

    oracle_client.close()
    elapsed = time.perf_counter() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(OracleRow)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")

    n_pass = sum(1 for r in rows
                 if r.oracle_ci_coverage >= args.confidence - 0.05 - 0.03)
    print(f"\n=== RQ1.4 Summary ===")
    print(f"  Configurations: {len(rows)}")
    print(f"  Oracle CI coverage ≥ 0.87: {n_pass}/{len(rows)}")
    print(f"  Wall-clock: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
