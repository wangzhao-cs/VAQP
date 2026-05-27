#!/usr/bin/env bash
# Run all RQ1 experiments. Each script writes a CSV to experiments/results/.
# Phase 0 (full LLM passes) runs once; subsequent runs are free from cache.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "====== R1.1  SEM_FILTER coverage ======"
python -m experiments.rq1_filter_coverage \
    --n_documents 1000 --n_trials 100 --sample_sizes 50 100 200 500

echo ""
echo "====== R1.2  SEM_GROUPBY coverage ======"
python -m experiments.rq1_groupby_coverage \
    --n_documents 1000 --n_trials 100 --sample_sizes 50 100 200 500

echo ""
echo "====== R1.3  SEM_TOPK coverage ======"
python -m experiments.rq1_topk_coverage \
    --n_documents 500 --n_trials 100 --sample_sizes 50 100 200 \
    --ks 10 20 50 --n_trec_queries 3

echo ""
echo "====== R1.4  Oracle CI coverage ======"
python -m experiments.rq1_oracle_coverage \
    --n_documents 1000 --n_trials 100 --sample_sizes 100 200

echo ""
echo "====== R1.5  Efficiency curve ======"
python -m experiments.rq1_efficiency \
    --n_documents 2000 --n_trials 200

echo ""
echo "====== R1.6  Bound method comparison ======"
python -m experiments.rq1_bounds_comparison \
    --n_documents 1000 --n_trials 200

echo ""
echo "====== All RQ1 experiments done ======"
ls -lh experiments/results/r1_*.csv
