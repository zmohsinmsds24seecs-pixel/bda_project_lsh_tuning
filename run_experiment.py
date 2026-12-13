"""Experiment runner.

Modes
  compare      model tuners vs grid search vs Optuna vs theory (main result table)
  prediction   predicted vs measured recall over random configurations
  sample_size  how tuning quality changes with the number of sample queries

Examples
  python run_experiment.py --synthetic --metric l2 --max-base 50000
  python run_experiment.py --hdf5 data/sift-128-euclidean.hdf5 --metric l2 --max-base 200000
  python run_experiment.py --hdf5 data/glove-100-angular.hdf5 --metric angular --mode prediction
"""
import argparse, csv, json, os, time
import numpy as np
from lsh_tuner.baselines import grid_search, optuna_search, theory_params
from lsh_tuner.data import brute_force_knn, load_fvecs, load_hdf5, make_synthetic
from lsh_tuner.evaluate import measure
from lsh_tuner.lsh import LSHIndex
from lsh_tuner.model import CostModel, build_distance_sample, predict, tune


def parse():
    a = argparse.ArgumentParser()
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--hdf5")
    g.add_argument("--fvecs", nargs=2, metavar=("BASE", "QUERY"))
    a.add_argument("--metric", choices=["l2", "angular"], default="l2")
    a.add_argument("--mode", choices=["compare", "prediction", "sample_size"], default="compare")
    a.add_argument("--max-base", type=int, default=50000)
    a.add_argument("--k", type=int, default=10)
    a.add_argument("--target-recall", type=float, default=0.9)
    a.add_argument("--n-sample-queries", type=int, default=200)
    a.add_argument("--n-test-queries", type=int, default=300)
    a.add_argument("--optuna-trials", type=int, default=30)
    a.add_argument("--n-configs", type=int, default=15)
    a.add_argument("--sample-sizes", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    a.add_argument("--out", default="results")
    a.add_argument("--seed", type=int, default=0)
    return a.parse_args()


def load(args):
    nq = args.n_sample_queries + args.n_test_queries
    if args.synthetic:
        return make_synthetic(n=args.max_base, n_queries=nq, metric=args.metric, seed=args.seed)
    if args.hdf5:
        name = os.path.basename(args.hdf5).split(".")[0]
        return load_hdf5(name, args.hdf5, args.metric, args.max_base, nq)
    return load_fvecs("fvecs", args.fvecs[0], args.fvecs[1], args.max_base, nq)


def final_eval(ds, cm, k, test_q, test_gt, K, L, w, seed):
    return measure(LSHIndex(ds.metric, K, L, w, seed).build(ds.base), test_q, test_gt, k, cm)


def row(method, tuning, m):
    return dict(method=method, K=m["K"], L=m["L"], w=None if m["w"] is None else round(float(m["w"]), 4),
                recall=round(m["recall"], 4), selectivity=round(m["selectivity"], 5),
                measured_cost=round(m["measured_cost"], 1), query_ms=round(m["query_ms"], 3),
                memory_mb=round(m["memory_mb"], 1), tuning_s=round(tuning["time"], 2),
                index_builds=tuning["builds"], feasible=tuning["feasible"],
                pred_recall=tuning.get("pred_recall"))


def show(rows, cols):
    print("  ".join(f"{c:>13}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r.get(c, '')):>13}" for c in cols))


def save(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"saved {path}")


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    ds, cm, k, R = load(args), CostModel(), args.k, args.target_recall
    base, n = ds.base, len(ds.base)
    tune_q = ds.queries[:args.n_sample_queries]
    test_q = ds.queries[args.n_sample_queries:args.n_sample_queries + args.n_test_queries]
    print(f"{ds.name}: n={n}, dim={base.shape[1]}, metric={ds.metric}, target recall={R}")

    t0 = time.perf_counter()
    val_gt, val_d = brute_force_knn(base, tune_q, k, ds.metric)
    test_gt, _ = brute_force_knn(base, test_q, k, ds.metric)
    print(f"exact neighbors computed in {time.perf_counter() - t0:.1f}s")
    sample = build_distance_sample(base, tune_q, k, ds.metric, nn_dists=val_d, seed=args.seed)
    r_med = float(np.median(sample.nn_dists))
    tag = f"{ds.name}_{args.mode}"

    if args.mode == "compare":
        rows = []
        for name, bg in [("model-empirical", "empirical"), ("model-gamma", "gamma")]:
            res = tune(sample, R, cm, bg_model=bg)
            m = final_eval(ds, cm, k, test_q, test_gt, res.K, res.L, res.w, args.seed)
            rows.append(row(name, dict(time=res.tuning_time, builds=0, feasible=res.feasible,
                                       pred_recall=round(res.pred_recall, 4)), m))
        if ds.metric == "l2":
            w_grid = [m_ * r_med for m_ in (2, 4, 8)]
            w_rng = (r_med, 16 * r_med)
        else:
            w_grid, w_rng = [None], None
        g = grid_search(base, ds.metric, tune_q, val_gt, k, R, cm,
                        K_grid=[4, 8, 12, 16, 20, 24], L_grid=[5, 10, 20, 40, 80, 160],
                        w_grid=w_grid, seed=args.seed)
        m = final_eval(ds, cm, k, test_q, test_gt, g["K"], g["L"], g["w"], args.seed)
        rows.append(row("grid-search", dict(time=g["tuning_time"],
                                            builds=g["n_builds"], feasible=g["feasible"]), m))
        try:
            o = optuna_search(base, ds.metric, tune_q, val_gt, k, R, cm, k_range=(4, 24),
                              l_range=(5, 200), w_range=w_rng, n_trials=args.optuna_trials, seed=args.seed)
            m = final_eval(ds, cm, k, test_q, test_gt, o["K"], o["L"], o["w"], args.seed)
            rows.append(row("optuna", dict(time=o["tuning_time"], builds=o["n_builds"],
                                           feasible=o["feasible"]), m))
        except ImportError:
            print("optuna not installed; skipping")
        w_t = 4 * r_med if ds.metric == "l2" else None
        th = theory_params(n, ds.metric, r_med, w=w_t)
        m = final_eval(ds, cm, k, test_q, test_gt, th["K"], th["L"], th["w"], args.seed)
        rows.append(row("theory" + ("(L capped)" if th["capped"] else ""),
                        dict(time=0.0, builds=0, feasible=True), m))
        show(rows, ["method", "K", "L", "recall", "selectivity", "measured_cost",
                    "query_ms", "memory_mb", "tuning_s", "pred_recall"])
        print("gamma fit of background distances:", sample.gamma_fit())

    elif args.mode == "prediction":
        from lsh_tuner.plots import scatter_pred_vs_actual
        rng = np.random.default_rng(args.seed)
        rows = []
        for _ in range(args.n_configs):
            K, L = int(rng.integers(4, 21)), int(rng.integers(5, 81))
            w = float(r_med * rng.choice([2, 4, 8])) if ds.metric == "l2" else None
            m = final_eval(ds, cm, k, test_q, test_gt, K, L, w, args.seed)
            pr, ps = predict(sample, K, L, w)
            rows.append(dict(K=K, L=L, w=w, pred_recall=round(pr, 4), recall=round(m["recall"], 4),
                             pred_selectivity=round(ps, 5), selectivity=round(m["selectivity"], 5)))
        show(rows, ["K", "L", "pred_recall", "recall", "pred_selectivity", "selectivity"])
        mae = np.mean([abs(r["pred_recall"] - r["recall"]) for r in rows])
        print(f"mean absolute recall error: {mae:.4f}")
        scatter_pred_vs_actual(rows, os.path.join(args.out, f"{tag}.png"), f"{ds.name}: MAE={mae:.3f}")

    else:  # sample_size
        rows = []
        for m_q in [s for s in args.sample_sizes if s <= len(tune_q)]:
            s = build_distance_sample(base, tune_q[:m_q], k, ds.metric, nn_dists=val_d[:m_q], seed=args.seed)
            res = tune(s, R, cm)
            m = final_eval(ds, cm, k, test_q, test_gt, res.K, res.L, res.w, args.seed)
            rows.append(dict(sample_queries=m_q, K=res.K, L=res.L, pred_recall=round(res.pred_recall, 4),
                             recall=round(m["recall"], 4), measured_cost=round(m["measured_cost"], 1),
                             tuning_s=round(res.tuning_time, 3)))
        show(rows, ["sample_queries", "K", "L", "pred_recall", "recall", "measured_cost", "tuning_s"])

    save(rows, os.path.join(args.out, f"{tag}.csv"))


if __name__ == "__main__":
    main()
