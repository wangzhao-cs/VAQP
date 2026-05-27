# VAQP: Approximate Query Processing with Auditable Confidence Intervals

This repository contains the reference implementation and paper artifacts for
**VAQP**, an approximate query processing framework for semantic predicates. VAQP
combines uniform sampling, finite-population confidence intervals, and a
lightweight model-agreement audit to estimate semantic filter, group-by, and
top-k queries with substantially fewer LLM calls than full execution.

## What is included

```text
vaqp/                  Core Python package
  audit/               Model-agreement audit verifier
  baselines/           Baseline estimators used in experiments
  bounds/              Concentration and confidence-interval utilities
  data/                Dataset loaders and synthetic workloads
  estimators/          Filter, group-by, top-k, and multi-query estimators
  llm/                 Mock, cached, disk-cached, and OpenAI LLM clients
experiments/           Experiment entry points
scripts/               Utility scripts and API smoke tests
tests/                 Unit tests
requirements.txt       Python dependencies
```

Generated result tables, local datasets, API keys, and LLM response caches are
not committed. They are ignored by `.gitignore`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
```

A lightweight synthetic coverage experiment can be run with:

```bash
python -m experiments.m1_count_coverage --n_trials 100
```

## Real LLM experiments

Real-model experiments use the OpenAI API through `vaqp.llm.OpenAIClient`.
Provide an API key either through an environment variable or a local key file:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
# or write the key to ./apikey; this file is gitignored
```

The default disk cache path is:

```text
.vaqp_llm_cache/cache.sqlite3
```

The cache is also gitignored. Do not commit API keys or model responses unless
you have verified that doing so is allowed by the relevant provider and dataset
licenses.

## Dataset locations

Dataset loaders use environment variables when local datasets are needed:

```bash
export VAQP_FEVER_ROOT="data/copenlu_fever_gold_evidence"
export VAQP_AMAZON_ROOT="data/amazon_reviews_2023"
export VAQP_TREC_COVID_ROOT="data/beir_trec_covid"
export VAQP_TREC_COVID_QRELS_ROOT="data/beir_trec_covid_qrels"
```

If these variables are not set, the loaders fall back to the corresponding
paths under `data/`. The `data/` directory is gitignored.

## Paper

The accompanying paper is:

> **VAQP: Approximate Query Processing with Auditable Confidence Intervals for Semantic Predicates**
> Xiuze Dong, Zhao Wang, Maosheng He, Wenxin Chen, Kangfei Xiao, Jiahui Liu, Runze Zhou, Qian Cheng.

## License

This project is released under the MIT License. See `LICENSE`.
