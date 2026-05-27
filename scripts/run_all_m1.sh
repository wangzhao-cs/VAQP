#!/usr/bin/env bash
# Reproduce all M1 experiments end-to-end.
#
# Cost: < $0.10 from a populated cache, ~$2 from a cold cache.
# Time: < 5 minutes from a populated cache, ~15 minutes from a cold cache.
#
# Usage (from the repo root):
#     bash scripts/run_all_m1.sh
#
# All output CSVs are written to ./experiments/results/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

mkdir -p experiments/results

echo "=========================================================="
echo "VAQP M1 EXPERIMENT ORCHESTRATOR"
echo "Repo: ${ROOT}"
echo "=========================================================="

echo ""
echo "[E0] Unit tests (sanity)..."
python3 -m pytest tests/ -q

echo ""
echo "[E1] Mock-LLM coverage (5 workloads x 6 sample sizes x 3 bounds x 1000 trials)"
python3 -m experiments.m1_count_coverage \
    --n_trials 1000 \
    --sample_sizes 25 50 100 200 500 1000 \
    --out experiments/results/e1_mock_coverage.csv

echo ""
echo "[E2] Real-LLM coverage with gpt-4o-mini + gpt-4o (4 workloads x 4 sample sizes x 200 trials)"
python3 -m experiments.m1_count_coverage_real \
    --population 1000 \
    --sample_sizes 50 100 200 500 \
    --n_trials 200 \
    --max_workers 24 \
    --cheap_model gpt-4o-mini \
    --oracle_model gpt-4o \
    --out experiments/results/e2_real_coverage.csv

echo ""
echo "[E3+E4] Audit robustness sweep (noise levels + thresholds, mock LLM)"
python3 -m experiments.m1_audit_robustness \
    --population 2000 \
    --sample_size 300 \
    --n_trials 300 \
    --noise_levels 0.00 0.05 0.10 0.15 0.20 0.30 0.50 \
    --thresholds 0.70 0.80 0.85 0.90 0.95 \
    --e3_threshold 0.85 \
    --e4_noise 0.15

echo ""
echo "[E5] Stress test with gpt-3.5-turbo as cheap (4 workloads x 4 sample sizes x 200 trials)"
python3 -m experiments.m1_count_coverage_real \
    --population 1000 \
    --sample_sizes 50 100 200 500 \
    --n_trials 200 \
    --max_workers 24 \
    --cheap_model gpt-3.5-turbo \
    --oracle_model gpt-4o \
    --out experiments/results/e5_stress_real.csv

echo ""
echo "[E6] Bias-corrected oracle CI vs un-corrected CI (real LLM)"
python3 -m experiments.m1_bias_corrected \
    --population 1000 \
    --sample_sizes 50 100 200 500 \
    --n_trials 200 \
    --cheap_model gpt-4o-mini \
    --oracle_model gpt-4o \
    --out experiments/results/e6_bias_corrected.csv

echo ""
echo "=========================================================="
echo "All M1 experiments complete. Results:"
echo "    experiments/results/e1_mock_coverage.csv"
echo "    experiments/results/e2_real_coverage.csv"
echo "    experiments/results/e3_audit_vs_noise.csv"
echo "    experiments/results/e4_audit_threshold.csv"
echo "    experiments/results/e5_stress_real.csv"
echo "    experiments/results/e6_bias_corrected.csv"
echo "Findings summary: experiments/M1_SUMMARY.md"
echo "=========================================================="
