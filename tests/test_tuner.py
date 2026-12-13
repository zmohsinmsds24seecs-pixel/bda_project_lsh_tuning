import math
import numpy as np
from lsh_tuner.collision import p_e2lsh, p_simhash, p_found
from lsh_tuner.data import make_synthetic, brute_force_knn
from lsh_tuner.evaluate import measure
from lsh_tuner.lsh import LSHIndex
from lsh_tuner.model import CostModel, build_distance_sample, min_tables, predict, tune


def test_e2lsh_probability_decreases_with_distance():
    p = p_e2lsh(np.linspace(0.1, 5, 50), 2.0)
    assert np.all(np.diff(p) < 0) and 0 < p.min() < p.max() < 1


def test_simhash_probability():
    assert abs(p_simhash(math.pi / 6) - (1 - 1 / 6)) < 1e-12
    assert p_simhash(0.0) == 1.0


def test_p_found_matches_textbook_formula():
    assert abs(p_found(0.8, 5, 10) - (1 - (1 - 0.8 ** 5) ** 10)) < 1e-9


def test_min_tables_matches_closed_form():
    p, K, R = np.array([0.8]), 5, 0.9
    expected = math.ceil(math.log(1 - R) / math.log(1 - p[0] ** K))  # = 6
    assert min_tables(p, K, R, 1000) == expected == 6


def test_brute_force_returns_sorted_exact_neighbors():
    ds = make_synthetic(n=2000, d=16, n_queries=5)
    ids, d = brute_force_knn(ds.base, ds.queries, 5)
    assert np.all(np.diff(d, axis=1) >= -1e-5)
    true = np.linalg.norm(ds.base - ds.queries[0], axis=1)
    assert set(ids[0]) == set(np.argsort(true)[:5])


def _check_metric(metric):
    ds = make_synthetic(n=20000, d=32, n_queries=500, metric=metric, seed=1)
    k, R = 10, 0.9
    tq, teq = ds.queries[:200], ds.queries[200:]
    _, d = brute_force_knn(ds.base, tq, k, metric)
    gt, _ = brute_force_knn(ds.base, teq, k, metric)
    s = build_distance_sample(ds.base, tq, k, metric, nn_dists=d)
    res = tune(s, R)
    assert res.feasible
    m = measure(LSHIndex(metric, res.K, res.L, res.w, 0).build(ds.base), teq, gt, k, CostModel())
    assert abs(m["recall"] - res.pred_recall) < 0.12, (m["recall"], res.pred_recall)
    assert m["selectivity"] < 0.5


def test_tuner_l2_prediction_close_to_measured():
    _check_metric("l2")


def test_tuner_angular_prediction_close_to_measured():
    _check_metric("angular")


def test_predict_recall_increases_with_L():
    ds = make_synthetic(n=5000, d=16, n_queries=60)
    s = build_distance_sample(ds.base, ds.queries, 10, "l2")
    w = float(np.median(s.nn_dists)) * 4
    assert predict(s, 8, 5, w)[0] < predict(s, 8, 50, w)[0]
