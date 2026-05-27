#!/usr/bin/env bash
# Reproduce all M2 / M4 / M5 experiments end-to-end.
#
# Cost: < $0.01 from a populated cache, < $0.05 from a cold cache.
# Time: ~1 minute from a populated cache, ~10 minutes from a cold cache.
#
# Usage (from the repo root):
#     bash scripts/run_all_m2.sh
#
# All output CSVs are written to ./experiments/results/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

mkdir -p experiments/results

echo "=========================================================="
echo "VAQP M2 / M4 / M5 EXPERIMENT ORCHESTRATOR"
echo "Repo: ${ROOT}"
echo "=========================================================="

echo ""
echo "[E0] Unit tests (sanity)..."
python3 -m pytest tests/ -q

echo ""
echo "[E7-mock] SEM_GROUPBY simultaneous coverage (3 workloads x 4 sample sizes x 300 trials)"
python3 -m experiments.m2_groupby_coverage \
    --population 1000 \
    --sample_sizes 50 100 200 500 \
    --n_trials 300 \
    --out experiments/results/e7_groupby_coverage.csv

echo ""
echo "[E7-real] SEM_GROUPBY with gpt-4o-mini (3 workloads x 3 sample sizes x 200 trials, N=500)"
python3 -m experiments.m2_groupby_coverage \
    --cheap_model gpt-4o-mini \
    --population 500 \
    --sample_sizes 50 100 200 \
    --n_trials 200 \
    --max_workers 32 \
    --out experiments/results/e7_groupby_coverage_real.csv

echo ""
echo "[E8-mock] SEM_TOPK rank-CI coverage (3 workloads x 3 sample sizes x 3 k values x 200 trials, N=1000)"
python3 -m experiments.m2_topk_coverage \
    --population 1000 \
    --sample_sizes 100 200 500 \
    --ks 20 50 100 \
    --n_trials 200 \
    --out experiments/results/e8_topk_coverage.csv

echo ""
echo "[E8-real] SEM_TOPK with gpt-4o-mini (3 workloads x 2 sample sizes x 2 k values x 200 trials, N=500)"
python3 -m experiments.m2_topk_coverage \
    --cheap_model gpt-4o-mini \
    --population 500 \
    --sample_sizes 100 200 \
    --ks 20 50 \
    --n_trials 200 \
    --max_workers 32 \
    --out experiments/results/e8_topk_coverage_real.csv

echo ""
echo "[E9] Multi-aggregate sample sharing (3 workloads x 3 sample sizes x 300 trials)"
python3 -m experiments.m4_shared_sampling \
    --sample_sizes 100 200 500 \
    --n_trials 300 \
    --out experiments/results/e9_shared_sampling.csv

echo ""
echo "[E10] Mini-SemAggBench end-to-end (10 queries, mock LLM)"
python3 -m experiments.m5_mini_benchmark \
    --population 1000 \
    --sample_size 300 \
    --out experiments/results/e10_mini_benchmark.csv

echo ""
echo "=========================================================="
echo "All M2 / M4 / M5 experiments complete. Results:"
echo "    experiments/results/e7_groupby_coverage.csv"
echo "    experiments/results/e7_groupby_coverage_real.csv"
echo "    experiments/results/e8_topk_coverage.csv"
echo "    experiments/results/e8_topk_coverage_real.csv"
echo "    experiments/results/e9_shared_sampling.csv"
echo "    experiments/results/e10_mini_benchmark.csv"
echo "Findings summary: experiments/M2_SUMMARY.md"
echo "=========================================================="
