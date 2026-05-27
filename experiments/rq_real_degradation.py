"""Real LLM degradation experiment: audit detection with real models.

Instead of simulating noise with NoisyMockLLMClient, uses actual model
pairs where the cheap model is known to be less accurate:

  - cheap = deepseek-chat, oracle = gpt-4o-mini
  - cheap = qwen-plus, oracle = gpt-4o-mini

Measures: agreement rate, audit safe_rate, coverage vs ground truth.
Shows that audit correctly detects when cheap-oracle agreement is low.

Run::

    python -m experiments.rq_real_degradation --n_documents 1000
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import load_fever_filter, load_amazon_filter, load_yelp_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.baselines.naive import naive_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class Row:
    dataset: str
    cheap_model: str
    oracle_model: str
    sample_size: int
    n_trials: int
    gt_count: int
    cheap_full_count: int
    oracle_full_count: int
    full_agreement_rate: float
    vaqp_coverage: float
    vaqp_mean_width: float
    naive_coverage: float
    naive_mean_width: float
    audit_safe_rate: float
    mean_agreement_lower: float


def _full_pass(wl, client, desc, max_workers):
    labels = [False] * len(wl)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(client.filter, wl.predicate, doc): i
            for i, doc in enumerate(wl.documents)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, leave=False):
            labels[futures[fut]] = bool(fut.result().label)
    return labels


MODEL_PAIRS = [
    ("deepseek-chat", "gpt-4o-mini"),
    ("qwen-plus", "gpt-4o-mini"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Real LLM degradation")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results" / "real_degradation.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)

    datasets: Dict[str, LabeledFilterWorkload] = {
        "FEVER": load_fever_filter(n_documents=args.n_documents, split="valid", seed=args.seed),
        "Amazon": load_amazon_filter(n_documents=args.n_documents, seed=args.seed),
        "Yelp": load_yelp_filter(n_documents=args.n_documents, seed=args.seed),
    }

    rows: List[Row] = []

    for ds_name, wl in datasets.items():
        gt_count = wl.true_count
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  N={len(wl)}  gt_count={gt_count}")

        for cheap_model, oracle_model in MODEL_PAIRS:
            cheap_inner = OpenAIClient(api_key=api_key, model=cheap_model)
            cheap_client = DiskCachedLLMClient(inner=cheap_inner, cache_path=CACHE_PATH)
            oracle_inner = OpenAIClient(api_key=api_key, model=oracle_model)
            oracle_client = DiskCachedLLMClient(inner=oracle_inner, cache_path=CACHE_PATH)

            print(f"\n  [{cheap_model} → {oracle_model}] Phase 0 ...")
            cheap_labels = _full_pass(wl, cheap_client, f"cheap/{cheap_model}", args.max_workers)
            oracle_labels = _full_pass(wl, oracle_client, f"oracle/{oracle_model}", args.max_workers)

            cheap_count = sum(cheap_labels)
            oracle_count = sum(oracle_labels)
            agreement = sum(1 for c, o in zip(cheap_labels, oracle_labels) if c == o) / len(wl)
            print(f"    cheap_count={cheap_count}  oracle_count={oracle_count}  agreement={agreement:.3f}")

            audit_cfg = AuditConfig(audit_fraction=0.20, min_agreement_lower=0.85, audit_alpha=0.05)

            for n_s in args.sample_sizes:
                if n_s > len(wl):
                    continue

                n_vaqp_cov = 0
                n_naive_cov = 0
                n_safe = 0
                vaqp_widths = []
                naive_widths = []
                agreement_lowers = []

                for t in range(args.n_trials):
                    rng = np.random.default_rng(args.seed + t + hash((ds_name, cheap_model, n_s)) % 10000)

                    # VAQP with audit
                    est = vaqp_count(
                        population=wl.documents, predicate=wl.predicate,
                        llm=cheap_client, sample_size=n_s,
                        confidence=args.confidence,
                        bound_method=BoundMethod.CLOPPER_PEARSON,
                        rng=rng, oracle=oracle_client, audit_config=audit_cfg)

                    if est.covers(gt_count):
                        n_vaqp_cov += 1
                    vaqp_widths.append(est.ci_width)

                    if est.audit_report is not None:
                        if est.audit_report.verdict is AuditVerdict.SAFE:
                            n_safe += 1
                        agreement_lowers.append(est.audit_report.agreement_lower)

                    # Naive (no audit)
                    rng2 = np.random.default_rng(args.seed + t + hash((ds_name, cheap_model, n_s)) % 10000)
                    est_n = naive_count(
                        population=wl.documents, predicate=wl.predicate,
                        llm=cheap_client, sample_size=n_s,
                        confidence=args.confidence, rng=rng2)
                    if est_n.covers(gt_count):
                        n_naive_cov += 1
                    naive_widths.append(est_n.ci_width)

                row = Row(
                    dataset=ds_name,
                    cheap_model=cheap_model,
                    oracle_model=oracle_model,
                    sample_size=n_s,
                    n_trials=args.n_trials,
                    gt_count=gt_count,
                    cheap_full_count=cheap_count,
                    oracle_full_count=oracle_count,
                    full_agreement_rate=agreement,
                    vaqp_coverage=n_vaqp_cov / args.n_trials,
                    vaqp_mean_width=float(np.mean(vaqp_widths)),
                    naive_coverage=n_naive_cov / args.n_trials,
                    naive_mean_width=float(np.mean(naive_widths)),
                    audit_safe_rate=n_safe / args.n_trials,
                    mean_agreement_lower=float(np.mean(agreement_lowers)) if agreement_lowers else float("nan"),
                )
                rows.append(row)
                print(f"    n={n_s}: VAQP cov={row.vaqp_coverage:.3f} w={row.vaqp_mean_width:.1f} "
                      f"safe={row.audit_safe_rate:.2f} agr_lo={row.mean_agreement_lower:.3f} | "
                      f"Naive cov={row.naive_coverage:.3f} w={row.naive_mean_width:.1f}")

            cheap_client.close()
            oracle_client.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(Row)]
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
