"""R3.2 — Audit fraction ablation on FEVER FILTER with oracle CI."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List

import numpy as np

from vaqp.audit.verifier import AuditConfig, AuditVerdict
from vaqp.data import load_fever_filter
from vaqp.estimators import BoundMethod, vaqp_count
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"


@dataclass
class Row:
    audit_fraction: float
    sample_size: int
    n_trials: int
    confidence: float
    gt_count: int
    cheap_full_count: int
    algo_coverage: float
    oracle_ci_coverage: float
    oracle_ci_mean_width: float
    audit_safe_rate: float


def main() -> None:
    parser = argparse.ArgumentParser(description="R3.2 audit ablation")
    parser.add_argument("--n_documents", type=int, default=1000)
    parser.add_argument("--n_trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "r3_audit.csv"))
    args = parser.parse_args()

    api_key = load_api_key(path=APIKEY_FILE)
    wl = load_fever_filter(n_documents=args.n_documents, split="valid", seed=args.seed)
    gt_count = wl.true_count

    cheap = DiskCachedLLMClient(
        inner=OpenAIClient(api_key=api_key, model="gpt-4o-mini"),
        cache_path=CACHE_PATH,
    )
    oracle = DiskCachedLLMClient(
        inner=OpenAIClient(api_key=api_key, model="gpt-4o"),
        cache_path=CACHE_PATH,
    )

    cheap_count = sum(1 for d in wl.documents if bool(cheap.filter(wl.predicate, d).label))

    rows: List[Row] = []
    for af in [0.05, 0.10, 0.20, 0.30, 0.50]:
        cfg = AuditConfig(audit_fraction=af, min_agreement_lower=0.80, audit_alpha=0.05)
        for ns in [100, 200]:
            n_algo = 0
            n_oracle = 0
            n_safe = 0
            widths = []
            for t in range(args.n_trials):
                est = vaqp_count(
                    population=wl.documents,
                    predicate=wl.predicate,
                    llm=cheap,
                    sample_size=ns,
                    confidence=0.95,
                    bound_method=BoundMethod.EMPIRICAL_BERNSTEIN,
                    rng=np.random.default_rng(args.seed + t + int(af * 1000)),
                    oracle=oracle,
                    audit_config=cfg,
                )
                if est.covers(cheap_count):
                    n_algo += 1
                if est.oracle_ci is not None:
                    if est.oracle_covers(gt_count):
                        n_oracle += 1
                    widths.append(est.oracle_ci_width)
                if est.audit_report is not None and est.audit_report.verdict is AuditVerdict.SAFE:
                    n_safe += 1
            row = Row(
                audit_fraction=af,
                sample_size=ns,
                n_trials=args.n_trials,
                confidence=0.95,
                gt_count=gt_count,
                cheap_full_count=cheap_count,
                algo_coverage=n_algo / args.n_trials,
                oracle_ci_coverage=n_oracle / args.n_trials,
                oracle_ci_mean_width=float(np.mean(widths)),
                audit_safe_rate=n_safe / args.n_trials,
            )
            rows.append(row)
            print(
                f"af={af:.2f} n={ns:>4} algo={row.algo_coverage:.3f} "
                f"oracle={row.oracle_ci_coverage:.3f} width={row.oracle_ci_mean_width:.1f} safe={row.audit_safe_rate:.2f}"
            )

    cheap.close()
    oracle.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        for row in rows:
            writer.writerow({f.name: getattr(row, f.name) for f in fields(Row)})
    print(f"\n>>> Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
