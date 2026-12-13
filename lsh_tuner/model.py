"""Sample-based recall/cost model and the (K, L, w) tuner -- the core of the project.

Recall model  : recall(K,L) = mean over true-neighbor distances d of 1-(1-p(d)^K)^L
Selectivity   : mean over background distances d of 1-(1-p(d)^K)^L   (fraction of data checked)
Cost model    : hash_cost*K*L + table_cost*L + cand_cost*n*selectivity   (distance-eval units)
Optimizer     : for each w and K, smallest L reaching the target recall (binary search),
                then the cheapest feasible (w, K, L).
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
from scipy import stats
from .collision import p_collision, p_found
from .data import brute_force_knn, pairwise_dists
from .lsh import LSHIndex


@dataclass
class CostModel:
    """Costs in units of one d-dimensional distance computation."""
    hash_cost: float = 1.0    # one hash function = one d-dim dot product
    table_cost: float = 2.0   # one bucket lookup (binary search + gather)
    cand_cost: float = 1.0    # exact distance for one candidate

    def cost(self, K, L, n, selectivity):
        return self.hash_cost * K * L + self.table_cost * L + self.cand_cost * n * selectivity


@dataclass
class DistanceSample:
    metric: str
    n: int
    k: int
    nn_dists: np.ndarray   # distances from sample queries to their true k-NN (full data)
    bg_dists: np.ndarray   # distances from sample queries to random data points
    _gamma: dict | None = field(default=None, repr=False)

    def gamma_fit(self, max_points=20000, seed=0):
        """Dong et al. (2008)-style gamma fit of squared background distances."""
        if self._gamma is None:
            rng = np.random.default_rng(seed)
            x = self.bg_dists.astype(np.float64) ** 2
            x = rng.choice(x, min(max_points, len(x)), replace=False)
            shape, _, scale = stats.gamma.fit(x, floc=0)
            ks = stats.kstest(x, "gamma", args=(shape, 0, scale))
            self._gamma = dict(shape=float(shape), scale=float(scale),
                               ks_stat=float(ks.statistic), ks_pvalue=float(ks.pvalue))
        return self._gamma

    def background(self, model="empirical"):
        if model == "empirical":
            return self.bg_dists
        if model == "gamma":
            g = self.gamma_fit()
            q = (np.arange(5000) + 0.5) / 5000
            return np.sqrt(stats.gamma.ppf(q, g["shape"], 0, g["scale"]))
        raise ValueError(model)


def build_distance_sample(base, queries, k, metric, n_ref=20000, max_bg=200000,
                          nn_dists=None, seed=0):
    """Distance statistics from a (small) set of sample queries.
    Cost is O(m * n * d) for the exact neighbors of the m sample queries.
    Pass nn_dists (m, k) if you already computed the exact neighbors."""
    rng = np.random.default_rng(seed)
    if nn_dists is None:
        _, nn_dists = brute_force_knn(base, queries, k, metric)
    ref = base[rng.choice(len(base), min(n_ref, len(base)), replace=False)]
    bg = pairwise_dists(queries, ref, metric).ravel()
    if len(bg) > max_bg:
        bg = rng.choice(bg, max_bg, replace=False)
    return DistanceSample(metric, len(base), k, np.asarray(nn_dists).ravel(), bg)


def predict(sample, K, L, w=None, bg_model="empirical"):
    """Predicted (recall, selectivity) for a configuration."""
    p_nn = p_collision(sample.metric, sample.nn_dists, w)
    p_bg = p_collision(sample.metric, sample.background(bg_model), w)
    return float(p_found(p_nn, K, L).mean()), float(p_found(p_bg, K, L).mean())


def min_tables(p_nn, K, target, l_max):
    """Smallest L with predicted recall >= target, or None if even l_max is not enough."""
    if p_found(p_nn, K, l_max).mean() < target:
        return None
    lo, hi = 1, l_max
    while lo < hi:
        mid = (lo + hi) // 2
        if p_found(p_nn, K, mid).mean() >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass
class TuningResult:
    metric: str
    K: int
    L: int
    w: float | None
    pred_recall: float
    pred_selectivity: float
    pred_cost: float
    feasible: bool
    tuning_time: float
    table: list = field(default_factory=list, repr=False)  # every feasible (w, K, L) tried


def tune(sample, target_recall, cost_model=None, k_min=2, k_max=40, l_max=None,
         mem_budget_bytes=None, w_multipliers=(1, 2, 4, 8, 16), bg_model="empirical"):
    t0 = time.perf_counter()
    cm = cost_model or CostModel()
    n = sample.n
    if l_max is None:
        l_max = 500 if mem_budget_bytes is None else max(
            1, int(mem_budget_bytes // (n * LSHIndex.BYTES_PER_ENTRY)))
    if sample.metric == "angular":
        k_max = min(k_max, 62)
        widths = [None]
    else:
        r = float(np.median(sample.nn_dists))
        widths = [m * r for m in w_multipliers]
    bg = sample.background(bg_model)

    table = []
    for w in widths:
        p_nn = p_collision(sample.metric, sample.nn_dists, w)
        p_bg = p_collision(sample.metric, bg, w)
        for K in range(k_min, k_max + 1):
            L = min_tables(p_nn, K, target_recall, l_max)
            if L is None:
                continue
            sel = float(p_found(p_bg, K, L).mean())
            table.append(dict(w=w, K=K, L=L, pred_recall=float(p_found(p_nn, K, L).mean()),
                              pred_selectivity=sel, pred_cost=cm.cost(K, L, n, sel)))
    elapsed = time.perf_counter() - t0
    if table:
        b = min(table, key=lambda r: r["pred_cost"])
        return TuningResult(sample.metric, b["K"], b["L"], b["w"], b["pred_recall"],
                            b["pred_selectivity"], b["pred_cost"], True, elapsed, table)
    # Fallback: target not reachable within l_max; return the most accurate setting.
    w = widths[len(widths) // 2]
    rec, sel = predict(sample, k_min, l_max, w, bg_model)
    return TuningResult(sample.metric, k_min, l_max, w, rec, sel,
                        cm.cost(k_min, l_max, n, sel), False, elapsed, [])
