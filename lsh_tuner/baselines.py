"""Baseline tuners to compare against: grid search, Optuna, and theory-prescribed parameters."""
from __future__ import annotations
import time
import numpy as np
from .collision import p_collision
from .evaluate import measure
from .lsh import LSHIndex


def _pick(records, target):
    ok = [r for r in records if r["recall"] >= target]
    return (min(ok, key=lambda r: r["measured_cost"]), True) if ok else \
           (max(records, key=lambda r: r["recall"]), False)


def grid_search(base, metric, val_q, val_gt, k, target, cost_model,
                K_grid, L_grid, w_grid=(None,), seed=0):
    """Exhaustive search. Strong version: one index with max(L_grid) tables is built per
    (w, K) and the smaller L values reuse its first tables (a naive grid would be slower)."""
    t0 = time.perf_counter()
    records, builds = [], 0
    for w in w_grid:
        for K in K_grid:
            idx = LSHIndex(metric, K, max(L_grid), w, seed).build(base)
            builds += 1
            for L in L_grid:
                records.append(measure(idx, val_q, val_gt, k, cost_model, n_tables=L))
    best, feasible = _pick(records, target)
    return dict(best, feasible=feasible, tuning_time=time.perf_counter() - t0,
                n_builds=builds, n_evals=len(records))


def optuna_search(base, metric, val_q, val_gt, k, target, cost_model,
                  k_range, l_range, w_range=None, n_trials=40, seed=0):
    """Bayesian-style black-box tuning (Optuna TPE). Each trial builds and tests a real index."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    records, n = [], len(base)

    def objective(trial):
        K = trial.suggest_int("K", *k_range)
        L = trial.suggest_int("L", *l_range, log=True)
        w = trial.suggest_float("w", *w_range, log=True) if metric == "l2" else None
        m = measure(LSHIndex(metric, K, L, w, seed).build(base), val_q, val_gt, k, cost_model)
        records.append(m)
        if m["recall"] >= target:
            return m["measured_cost"]
        return n * (1.0 + 10.0 * (target - m["recall"]))  # infeasible: worse than a full scan

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best, feasible = _pick(records, target)
    return dict(best, feasible=feasible, tuning_time=time.perf_counter() - t0,
                n_builds=len(records), n_evals=len(records))


def theory_params(n, metric, r, c=2.0, w=None, l_cap=2000):
    """Textbook LSH: K = ln n / ln(1/p2), L = n^rho, with p1 = p(r), p2 = p(c*r).
    Gives a (c)-approximation guarantee, not a recall target; L is capped for memory."""
    p1 = float(p_collision(metric, r, w))
    p2 = float(p_collision(metric, c * r, w))
    K = int(np.ceil(np.log(n) / np.log(1.0 / p2)))
    rho = np.log(1.0 / p1) / np.log(1.0 / p2)
    L = int(np.ceil(n ** rho))
    capped = L > l_cap
    return dict(K=min(K, 62 if metric == "angular" else K), L=min(L, l_cap),
                w=w, rho=float(rho), capped=capped)
