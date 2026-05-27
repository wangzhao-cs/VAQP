"""Reviewer-requested experiments for VAQP revision.

Exp 1: Hypergeometric exact inversion vs CP+FPC (filter/group-by)
Exp 2: Audit sensitivity ablation (m, tau_a)
Exp 3: Sison-Glaz / Goodman vs Bonferroni (group-by simultaneous CI)
Exp 4: SUPG + cheap embedding proxy vs LLM proxy
Exp 5: Top-k tie stress test (synthetic data)

Run:
    python -m experiments.reviewer_experiments
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import hypergeom
from tqdm import tqdm

from vaqp.bounds import binomial_lower_bound, clopper_pearson_interval
from vaqp.data import load_amazon_filter, load_fever_filter, load_yelp_filter
from vaqp.data.real_workload import LabeledFilterWorkload
from vaqp.estimators.base import BoundMethod
from vaqp.llm import DiskCachedLLMClient, OpenAIClient, load_api_key

CACHE_PATH = ".vaqp_llm_cache/cache.sqlite3"
APIKEY_FILE = "apikey"
RESULTS_DIR = Path(__file__).parent / "results" / "reviewer"
CHEAP_MODELS = ["gpt-4o-mini", "deepseek-chat", "qwen-plus"]


# =============================================================================
# Utility: get full-population cheap labels from cache (no API calls)
# =============================================================================

def _get_cached_labels(
    wl: LabeledFilterWorkload,
    client: DiskCachedLLMClient,
) -> np.ndarray:
    """Get cheap-model labels for the full population from disk cache."""
    labels = np.zeros(len(wl), dtype=float)
    for i, doc in enumerate(wl.documents):
        resp = client.filter(wl.predicate, doc)
        labels[i] = float(bool(resp.label))
    return labels


# =============================================================================
# Exp 1: Hypergeometric exact inversion vs CP+FPC
# =============================================================================

def hypergeometric_ci(k: int, n: int, N: int, alpha: float) -> Tuple[float, float]:
    """Exact CI for the number of successes K in a population of size N,
    given k successes in a sample of size n drawn without replacement.

    Inverts the hypergeometric CDF: find smallest K_lo s.t.
    P(X >= k | N, K_lo, n) >= alpha/2 and largest K_hi s.t.
    P(X <= k | N, K_hi, n) >= alpha/2.
    """
    # Lower bound: largest K s.t. P(X >= k) < alpha/2
    lo = 0
    for K in range(0, N + 1):
        # P(X >= k) = 1 - P(X <= k-1)
        if k == 0:
            p_ge_k = 1.0
        else:
            p_ge_k = 1.0 - hypergeom.cdf(k - 1, N, K, n)
        if p_ge_k >= alpha / 2.0:
            lo = K
            break
    else:
        lo = 0

    # Upper bound: smallest K s.t. P(X <= k) < alpha/2
    hi = N
    for K in range(N, -1, -1):
        p_le_k = hypergeom.cdf(k, N, K, n)
        if p_le_k >= alpha / 2.0:
            hi = K
            break
    else:
        hi = N

    return float(lo), float(hi)


def hypergeometric_ci_bisect(k: int, n: int, N: int, alpha: float) -> Tuple[float, float]:
    """Bisection-based hypergeometric CI (faster than linear scan)."""
    # Lower bound: largest K_lo s.t. P(X >= k | N, K_lo, n) >= alpha/2
    def p_ge_k(K):
        if k == 0:
            return 1.0
        return 1.0 - float(hypergeom.cdf(k - 1, N, K, n))

    lo_lo, lo_hi = 0, N
    while lo_lo < lo_hi:
        mid = (lo_lo + lo_hi) // 2
        if p_ge_k(mid) >= alpha / 2.0:
            lo_hi = mid
        else:
            lo_lo = mid + 1
    K_lo = lo_lo

    # Upper bound: smallest K_hi s.t. P(X <= k | N, K_hi, n) >= alpha/2
    def p_le_k(K):
        return float(hypergeom.cdf(k, N, K, n))

    hi_lo, hi_hi = 0, N
    while hi_lo < hi_hi:
        mid = (hi_lo + hi_hi + 1) // 2
        if p_le_k(mid) >= alpha / 2.0:
            hi_lo = mid
        else:
            hi_hi = mid - 1
    K_hi = hi_lo

    return float(K_lo), float(K_hi)


def cp_fpc_ci(k: int, n: int, N: int, alpha: float) -> Tuple[float, float]:
    """CP + FPC interval as implemented in the paper."""
    p_hat = k / n
    lo, hi = clopper_pearson_interval(k, n, alpha)
    fpc = math.sqrt((N - n) / N)
    p_lo = p_hat - (p_hat - lo) * fpc
    p_hi = p_hat + (hi - p_hat) * fpc
    return max(0.0, p_lo) * N, min(1.0, p_hi) * N


def cp_no_fpc_ci(k: int, n: int, N: int, alpha: float) -> Tuple[float, float]:
    """CP without FPC (conservative baseline)."""
    lo, hi = clopper_pearson_interval(k, n, alpha)
    return lo * N, hi * N


@dataclass
class Exp1Row:
    dataset: str
    model: str
    sample_size: int
    method: str  # "hypergeometric", "cp_fpc", "cp_no_fpc"
    coverage: float
    mean_width: float
    relative_width: float
    n_trials: int


def run_exp1(
    datasets: Dict[str, LabeledFilterWorkload],
    models_clients: Dict[str, DiskCachedLLMClient],
    sample_sizes: List[int] = [50, 100, 200, 500],
    n_trials: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> List[Exp1Row]:
    """Exp 1: Compare hypergeometric, CP+FPC, CP (no FPC)."""
    print("\n" + "=" * 60)
    print("EXP 1: Hypergeometric vs CP+FPC vs CP (no FPC)")
    print("=" * 60)

    rows: List[Exp1Row] = []
    for ds_name, wl in datasets.items():
        N = len(wl)
        gt_count = wl.true_count
        for model_name, client in models_clients.items():
            full_labels = _get_cached_labels(wl, client)
            cheap_count = int(full_labels.sum())
            for n_s in sample_sizes:
                if n_s > N:
                    continue
                results = {m: {"cov": 0, "widths": []} for m in ["hypergeometric", "cp_fpc", "cp_no_fpc"]}
                for t in range(n_trials):
                    rng = np.random.default_rng(seed + t)
                    idx = rng.choice(N, size=n_s, replace=False)
                    k = int(full_labels[idx].sum())

                    # Hypergeometric exact
                    lo_h, hi_h = hypergeometric_ci_bisect(k, n_s, N, alpha)
                    if lo_h <= cheap_count <= hi_h:
                        results["hypergeometric"]["cov"] += 1
                    results["hypergeometric"]["widths"].append(hi_h - lo_h)

                    # CP + FPC
                    lo_f, hi_f = cp_fpc_ci(k, n_s, N, alpha)
                    if lo_f <= cheap_count <= hi_f:
                        results["cp_fpc"]["cov"] += 1
                    results["cp_fpc"]["widths"].append(hi_f - lo_f)

                    # CP no FPC
                    lo_n, hi_n = cp_no_fpc_ci(k, n_s, N, alpha)
                    if lo_n <= cheap_count <= hi_n:
                        results["cp_no_fpc"]["cov"] += 1
                    results["cp_no_fpc"]["widths"].append(hi_n - lo_n)

                for method, res in results.items():
                    cov = res["cov"] / n_trials
                    mw = float(np.mean(res["widths"]))
                    rw = mw / N
                    rows.append(Exp1Row(
                        dataset=ds_name, model=model_name, sample_size=n_s,
                        method=method, coverage=cov, mean_width=mw,
                        relative_width=rw, n_trials=n_trials,
                    ))
                    tag = "✓" if cov >= 0.95 - 0.02 else "✗"
                    print(f"  {ds_name:8s} {model_name:15s} n={n_s:>4} "
                          f"{method:16s} cov={cov:.3f}{tag} width={mw:.1f}")
    return rows


# =============================================================================
# Exp 2: Audit sensitivity ablation (m, tau_a)
# =============================================================================

@dataclass
class Exp2Row:
    dataset: str
    model: str
    sample_size: int
    m: int
    tau_a: float
    safe_rate: float
    mean_p_L: float
    coverage_when_safe: float
    coverage_overall: float
    n_trials: int


def run_exp2(
    datasets: Dict[str, LabeledFilterWorkload],
    models_clients: Dict[str, DiskCachedLLMClient],
    oracle_clients: Dict[str, DiskCachedLLMClient],
    sample_size: int = 200,
    m_values: List[int] = [10, 20, 30, 50],
    tau_values: List[float] = [0.80, 0.85, 0.90, 0.95],
    n_trials: int = 200,
    alpha: float = 0.05,
    audit_alpha: float = 0.05,
    seed: int = 42,
) -> List[Exp2Row]:
    """Exp 2: Sensitivity of audit to m and tau_a."""
    print("\n" + "=" * 60)
    print("EXP 2: Audit sensitivity (m, tau_a)")
    print("=" * 60)

    rows: List[Exp2Row] = []
    for ds_name, wl in datasets.items():
        N = len(wl)
        gt_count = wl.true_count
        for model_name, client in models_clients.items():
            full_labels = _get_cached_labels(wl, client)
            cheap_count = int(full_labels.sum())

            # Get oracle labels
            oracle_name = "gpt-4o-mini"
            if oracle_name not in oracle_clients:
                continue
            oracle_client = oracle_clients[oracle_name]
            oracle_labels = _get_cached_labels(wl, oracle_client)

            for m in m_values:
                for tau_a in tau_values:
                    n_safe = 0
                    n_cov_safe = 0
                    n_cov_all = 0
                    p_Ls = []
                    for t in range(n_trials):
                        rng = np.random.default_rng(seed + t)
                        idx = rng.choice(N, size=sample_size, replace=False)
                        sample_labels = full_labels[idx]
                        k = int(sample_labels.sum())

                        # CI (CP + FPC)
                        lo, hi = cp_fpc_ci(k, sample_size, N, alpha)
                        covers = lo <= cheap_count <= hi
                        if covers:
                            n_cov_all += 1

                        # Audit: pick m from sample
                        audit_idx = rng.choice(sample_size, size=min(m, sample_size), replace=False)
                        sample_cheap = full_labels[idx[audit_idx]]
                        sample_oracle = oracle_labels[idx[audit_idx]]
                        n_agree = int(np.sum(sample_cheap == sample_oracle))
                        p_L = binomial_lower_bound(n_agree, len(audit_idx), audit_alpha)
                        p_Ls.append(p_L)

                        is_safe = p_L >= tau_a
                        if is_safe:
                            n_safe += 1
                            if covers:
                                n_cov_safe += 1

                    safe_rate = n_safe / n_trials
                    mean_pL = float(np.mean(p_Ls))
                    cov_safe = n_cov_safe / max(n_safe, 1)
                    cov_all = n_cov_all / n_trials

                    rows.append(Exp2Row(
                        dataset=ds_name, model=model_name,
                        sample_size=sample_size, m=m, tau_a=tau_a,
                        safe_rate=safe_rate, mean_p_L=mean_pL,
                        coverage_when_safe=cov_safe,
                        coverage_overall=cov_all, n_trials=n_trials,
                    ))
                    print(f"  {ds_name:8s} {model_name:15s} m={m:>3} "
                          f"tau={tau_a:.2f} safe={safe_rate:.3f} "
                          f"pL={mean_pL:.3f} cov|safe={cov_safe:.3f}")
    return rows


# =============================================================================
# Exp 3: Sison-Glaz / Goodman vs Bonferroni (group-by)
# =============================================================================

def _goodman_simultaneous_ci(
    counts: np.ndarray, n: int, K: int, alpha: float, N: int,
) -> List[Tuple[float, float]]:
    """Goodman (1965) simultaneous CI for multinomial proportions.

    Uses chi-squared quantile for simultaneous coverage.
    """
    from scipy.stats import chi2
    c = chi2.ppf(1.0 - alpha, 1)  # chi2(1) quantile
    cis = []
    for j in range(K):
        p_hat = counts[j] / n
        # Goodman formula: solve quadratic for p
        a = n + c
        b = -(2 * n * p_hat + c)
        d = n * p_hat ** 2
        discriminant = max(0.0, b ** 2 - 4 * a * d)
        lo = (-b - math.sqrt(discriminant)) / (2 * a)
        hi = (-b + math.sqrt(discriminant)) / (2 * a)
        lo = max(0.0, lo)
        hi = min(1.0, hi)
        # Scale by N
        cis.append((lo * N, hi * N))
    return cis


def _bonferroni_cp_ci(
    counts: np.ndarray, n: int, K: int, alpha: float, N: int,
) -> List[Tuple[float, float]]:
    """Bonferroni-CP: per-class CP at alpha/K, as in the paper."""
    per_alpha = alpha / K
    fpc = math.sqrt((N - n) / N) if n < N else 0.0
    cis = []
    for j in range(K):
        k_j = int(counts[j])
        p_hat = k_j / n
        lo, hi = clopper_pearson_interval(k_j, n, per_alpha)
        lo = p_hat - (p_hat - lo) * fpc
        hi = p_hat + (hi - p_hat) * fpc
        cis.append((max(0.0, lo) * N, min(1.0, hi) * N))
    return cis


@dataclass
class Exp3Row:
    dataset: str
    model: str
    sample_size: int
    method: str  # "bonferroni_cp", "goodman"
    joint_coverage: float
    mean_total_width: float
    n_trials: int


def run_exp3(
    N_values: List[int] = [500, 1000, 2000],
    K_values: List[int] = [3, 5, 8],
    sample_sizes: List[int] = [50, 100, 200],
    n_trials: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> List[Exp3Row]:
    """Exp 3: Bonferroni-CP vs Goodman simultaneous CI for group-by.

    Uses synthetic multinomial populations to avoid needing LLM classify cache.
    Covers uniform and skewed class distributions.
    """
    print("\n" + "=" * 60)
    print("EXP 3: Bonferroni-CP vs Goodman (group-by, synthetic)")
    print("=" * 60)

    rows: List[Exp3Row] = []
    scenarios = [
        ("uniform", None),       # uniform across classes
        ("skewed",  None),       # Zipf-like skew
    ]

    for N in N_values:
        for K in K_values:
            for scenario_name, _ in scenarios:
                rng_pop = np.random.default_rng(seed)
                if scenario_name == "uniform":
                    probs = np.ones(K) / K
                else:  # skewed
                    probs = 1.0 / np.arange(1, K + 1, dtype=float)
                    probs /= probs.sum()

                # Generate population class labels
                pop_labels = rng_pop.choice(K, size=N, p=probs)
                true_counts = np.array([np.sum(pop_labels == j) for j in range(K)], dtype=float)

                ds_name = f"synth_{scenario_name}_K{K}_N{N}"

                for n_s in sample_sizes:
                    if n_s > N:
                        continue
                    results = {m: {"cov": 0, "widths": []} for m in ["bonferroni_cp", "goodman"]}
                    for t in range(n_trials):
                        rng = np.random.default_rng(seed + t + 1)
                        idx = rng.choice(N, size=n_s, replace=False)
                        sample_labels = pop_labels[idx]
                        sample_counts = np.array([np.sum(sample_labels == j) for j in range(K)], dtype=float)

                        # Bonferroni-CP
                        cis_b = _bonferroni_cp_ci(sample_counts, n_s, K, alpha, N)
                        covers_b = all(cis_b[j][0] <= true_counts[j] <= cis_b[j][1] for j in range(K))
                        if covers_b:
                            results["bonferroni_cp"]["cov"] += 1
                        results["bonferroni_cp"]["widths"].append(sum(ci[1] - ci[0] for ci in cis_b))

                        # Goodman
                        cis_g = _goodman_simultaneous_ci(sample_counts, n_s, K, alpha, N)
                        covers_g = all(cis_g[j][0] <= true_counts[j] <= cis_g[j][1] for j in range(K))
                        if covers_g:
                            results["goodman"]["cov"] += 1
                        results["goodman"]["widths"].append(sum(ci[1] - ci[0] for ci in cis_g))

                    for method, res in results.items():
                        cov = res["cov"] / n_trials
                        mw = float(np.mean(res["widths"]))
                        rows.append(Exp3Row(
                            dataset=ds_name, model=scenario_name, sample_size=n_s,
                            method=method, joint_coverage=cov,
                            mean_total_width=mw, n_trials=n_trials,
                        ))
                        tag = "✓" if cov >= 0.95 - 0.02 else "✗"
                        print(f"  {ds_name:30s} n={n_s:>4} "
                              f"{method:16s} joint_cov={cov:.3f}{tag} total_w={mw:.1f}")
    return rows


# =============================================================================
# Exp 4: SUPG + embedding proxy
# =============================================================================

@dataclass
class Exp4Row:
    dataset: str
    proxy_type: str  # "llm" or "embedding"
    sample_size: int
    proxy_calls: int
    oracle_calls: int
    total_calls: int
    coverage: float
    mean_width: float
    n_trials: int


def _embedding_proxy_scores(wl: LabeledFilterWorkload) -> np.ndarray:
    """Simple TF-IDF cosine similarity as a cheap embedding proxy."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    doc_vecs = vectorizer.fit_transform(wl.documents)
    query_vec = vectorizer.transform([wl.predicate])
    scores = cosine_similarity(query_vec, doc_vecs).flatten()
    # Normalize to [0, 1]
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    return scores


def run_exp4(
    datasets: Dict[str, LabeledFilterWorkload],
    models_clients: Dict[str, DiskCachedLLMClient],
    sample_size: int = 200,
    n_trials: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> List[Exp4Row]:
    """Exp 4: SUPG with LLM proxy vs embedding proxy."""
    print("\n" + "=" * 60)
    print("EXP 4: SUPG LLM proxy vs embedding proxy")
    print("=" * 60)

    rows: List[Exp4Row] = []
    for ds_name, wl in datasets.items():
        N = len(wl)
        gt_count = wl.true_count

        # Embedding proxy scores (zero LLM cost)
        emb_scores = _embedding_proxy_scores(wl)

        for model_name, client in models_clients.items():
            full_labels = _get_cached_labels(wl, client)
            cheap_count = int(full_labels.sum())

            # LLM proxy scores (= cheap model confidence, use labels as proxy)
            llm_proxy_scores = full_labels  # binary 0/1 as proxy

            for proxy_type, proxy_scores in [("llm", llm_proxy_scores), ("embedding", emb_scores)]:
                proxy_calls = N if proxy_type == "llm" else 0  # embedding is free
                n_cov = 0
                widths = []
                for t in range(n_trials):
                    rng = np.random.default_rng(seed + t)
                    ps = np.asarray(proxy_scores, dtype=float)

                    # Stratified sampling (SUPG-style)
                    threshold = 0.5
                    high_idx = np.where(ps >= threshold)[0]
                    low_idx = np.where(ps < threshold)[0]
                    N_h, N_l = len(high_idx), len(low_idx)

                    # Allocate samples
                    n_h = max(1, int(round(sample_size * N_h / N))) if N_h > 0 else 0
                    n_l = sample_size - n_h
                    n_h = min(n_h, N_h)
                    n_l = min(n_l, N_l)

                    # Sample and get labels from cache
                    count_h = 0
                    if n_h > 0:
                        sel_h = rng.choice(N_h, size=n_h, replace=False)
                        count_h = int(full_labels[high_idx[sel_h]].sum())
                    count_l = 0
                    if n_l > 0:
                        sel_l = rng.choice(N_l, size=n_l, replace=False)
                        count_l = int(full_labels[low_idx[sel_l]].sum())

                    # Stratified estimate + Hoeffding CI
                    p_h = count_h / max(n_h, 1)
                    p_l = count_l / max(n_l, 1)
                    point = p_h * N_h + p_l * N_l
                    t_h = math.sqrt(math.log(4.0 / alpha) / (2.0 * max(n_h, 1)))
                    t_l = math.sqrt(math.log(4.0 / alpha) / (2.0 * max(n_l, 1)))
                    ci_lo = max(0.0, (p_h - t_h) * N_h + (p_l - t_l) * N_l)
                    ci_hi = min(float(N), (p_h + t_h) * N_h + (p_l + t_l) * N_l)

                    if ci_lo <= cheap_count <= ci_hi:
                        n_cov += 1
                    widths.append(ci_hi - ci_lo)

                cov = n_cov / n_trials
                mw = float(np.mean(widths))
                rows.append(Exp4Row(
                    dataset=ds_name, proxy_type=proxy_type,
                    sample_size=sample_size,
                    proxy_calls=proxy_calls, oracle_calls=sample_size,
                    total_calls=proxy_calls + sample_size,
                    coverage=cov, mean_width=mw, n_trials=n_trials,
                ))
                print(f"  {ds_name:8s} {model_name:15s} proxy={proxy_type:10s} "
                      f"calls={proxy_calls + sample_size:>5} cov={cov:.3f} w={mw:.1f}")
    return rows


# =============================================================================
# Exp 5: Top-k tie stress test
# =============================================================================

@dataclass
class Exp5Row:
    scenario: str
    N: int
    n: int
    k: int
    tie_fraction: float
    coverage: float
    mean_width: float
    n_trials: int


def run_exp5(
    N_values: List[int] = [500, 1000, 2000],
    sample_sizes: List[int] = [50, 100, 200],
    k: int = 50,
    tie_fractions: List[float] = [0.0, 0.1, 0.3, 0.5],
    n_trials: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> List[Exp5Row]:
    """Exp 5: Top-k coverage under ties and discrete scores."""
    print("\n" + "=" * 60)
    print("EXP 5: Top-k tie stress test")
    print("=" * 60)

    rows: List[Exp5Row] = []
    for N in N_values:
        for tie_frac in tie_fractions:
            # Generate synthetic scores
            rng_data = np.random.default_rng(seed)
            n_unique = max(2, int(N * (1.0 - tie_frac)))
            unique_scores = rng_data.uniform(0, 1, size=n_unique)
            # Fill with repeats to create ties
            pop_scores = np.zeros(N)
            pop_scores[:n_unique] = unique_scores
            for i in range(n_unique, N):
                pop_scores[i] = unique_scores[rng_data.integers(0, n_unique)]
            rng_data.shuffle(pop_scores)

            # True rank at threshold = k-th largest score
            sorted_scores = np.sort(pop_scores)[::-1]
            tau = sorted_scores[min(k - 1, N - 1)]
            true_rank = int(np.sum(pop_scores >= tau - 1e-12))

            for n_s in sample_sizes:
                if n_s > N:
                    continue
                n_cov = 0
                widths = []
                for t in range(n_trials):
                    rng = np.random.default_rng(seed + t + 1)
                    idx = rng.choice(N, size=n_s, replace=False)
                    sample_scores = pop_scores[idx]

                    # Top-k in sample
                    target_frac = k / N
                    k_target = max(1, int(round(target_frac * n_s)))
                    k_target = min(k_target, n_s)
                    order = np.argsort(-sample_scores)
                    threshold = float(sample_scores[order[k_target - 1]])

                    # Count at or above threshold
                    n_above = int(np.sum(sample_scores >= threshold - 1e-12))

                    # CP rank CI
                    p_lo, p_hi = clopper_pearson_interval(n_above, n_s, alpha)
                    rank_lo = max(1, int(np.floor(p_lo * N)))
                    rank_hi = min(N, int(np.ceil(p_hi * N)))

                    if rank_lo <= true_rank <= rank_hi:
                        n_cov += 1
                    widths.append(rank_hi - rank_lo)

                cov = n_cov / n_trials
                mw = float(np.mean(widths))
                scenario = f"N={N},tie={tie_frac:.0%}"
                rows.append(Exp5Row(
                    scenario=scenario, N=N, n=n_s, k=k,
                    tie_fraction=tie_frac, coverage=cov,
                    mean_width=mw, n_trials=n_trials,
                ))
                tag = "✓" if cov >= 0.95 - 0.02 else "✗"
                print(f"  N={N:>5} tie={tie_frac:.1f} n={n_s:>4} "
                      f"cov={cov:.3f}{tag} width={mw:.1f}")
    return rows


# =============================================================================
# Main
# =============================================================================

def _save_csv(rows, filename: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    if not rows:
        return
    field_names = [f.name for f in fields(rows[0].__class__)]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_names)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in field_names})
    print(f"  >>> Saved {len(rows)} rows to {path}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps", nargs="+", type=int, default=[1, 2, 3, 4, 5],
                        help="Which experiments to run (e.g. --exps 3 4 5)")
    args = parser.parse_args()
    exps = set(args.exps)

    t0 = time.perf_counter()

    api_key = load_api_key(path=APIKEY_FILE)

    # Load datasets (filter workloads) — only if needed
    datasets_filter: Dict[str, LabeledFilterWorkload] = {}
    models_clients: Dict[str, DiskCachedLLMClient] = {}
    if exps & {1, 2, 4}:
        print("Loading datasets...")
        datasets_filter = {
            "FEVER": load_fever_filter(n_documents=1000, split="valid", seed=0),
            "Amazon": load_amazon_filter(n_documents=1000, seed=0),
            "Yelp": load_yelp_filter(n_documents=1000, seed=0),
        }
        for model in CHEAP_MODELS:
            inner = OpenAIClient(api_key=api_key, model=model)
            models_clients[model] = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)

    if 1 in exps:
        rows1 = run_exp1(datasets_filter, models_clients)
        _save_csv(rows1, "exp1_hypergeometric.csv")

    if 2 in exps:
        oracle_clients = {"gpt-4o-mini": models_clients["gpt-4o-mini"]}
        cheap_for_audit = {k: v for k, v in models_clients.items() if k != "gpt-4o-mini"}
        rows2 = run_exp2(datasets_filter, cheap_for_audit, oracle_clients)
        _save_csv(rows2, "exp2_audit_sensitivity.csv")

    if 3 in exps:
        rows3 = run_exp3()
        _save_csv(rows3, "exp3_simultaneous_ci.csv")

    if 4 in exps:
        if not models_clients:
            print("Loading datasets for Exp 4...")
            datasets_filter = {
                "FEVER": load_fever_filter(n_documents=1000, split="valid", seed=0),
                "Amazon": load_amazon_filter(n_documents=1000, seed=0),
                "Yelp": load_yelp_filter(n_documents=1000, seed=0),
            }
            inner = OpenAIClient(api_key=api_key, model="gpt-4o-mini")
            models_clients["gpt-4o-mini"] = DiskCachedLLMClient(inner=inner, cache_path=CACHE_PATH)
        rows4 = run_exp4(datasets_filter, {"gpt-4o-mini": models_clients["gpt-4o-mini"]})
        _save_csv(rows4, "exp4_supg_proxy.csv")

    if 5 in exps:
        rows5 = run_exp5()
        _save_csv(rows5, "exp5_topk_ties.csv")

    for c in models_clients.values():
        c.close()

    elapsed = time.perf_counter() - t0
    print(f"\n{'=' * 60}")
    print(f"Reviewer experiments {sorted(exps)} done in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
