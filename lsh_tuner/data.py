"""Dataset loaders, synthetic data, and exact (brute-force) nearest neighbors."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Dataset:
    name: str
    base: np.ndarray
    queries: np.ndarray
    metric: str  # "l2" or "angular"


def normalize(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def read_fvecs(path, max_rows=None):
    """Read the TEXMEX .fvecs format (SIFT1M, GIST1M)."""
    raw = np.fromfile(path, dtype=np.int32)
    dim = raw[0]
    mat = raw.reshape(-1, dim + 1)
    if max_rows:
        mat = mat[:max_rows]
    return mat[:, 1:].copy().view(np.float32)


def load_fvecs(name, base_path, query_path, max_base=None, n_queries=None):
    base = read_fvecs(base_path, max_base)
    queries = read_fvecs(query_path, n_queries)
    return Dataset(name, base, queries, "l2")


def load_hdf5(name, path, metric, max_base=None, n_queries=None):
    """ann-benchmarks files (sift-128-euclidean, gist-960-euclidean, glove-100-angular)."""
    import h5py
    with h5py.File(path, "r") as f:
        base = np.array(f["train"][:max_base] if max_base else f["train"], dtype=np.float32)
        queries = np.array(f["test"][:n_queries] if n_queries else f["test"], dtype=np.float32)
    if metric == "angular":
        base, queries = normalize(base), normalize(queries)
    return Dataset(name, base, queries, metric)


def make_synthetic(n=50000, d=64, n_queries=1000, n_clusters=50, metric="l2", seed=0):
    """Gaussian-mixture data. Queries are held-out points from the same mixture."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3.0, size=(n_clusters, d))
    def draw(m):
        c = rng.integers(0, n_clusters, size=m)
        return (centers[c] + rng.normal(0, 1.0, size=(m, d))).astype(np.float32)
    base, queries = draw(n), draw(n_queries)
    if metric == "angular":
        base, queries = normalize(base), normalize(queries)
    return Dataset(f"synthetic-{metric}", base, queries, metric)


def pairwise_dists(Q, R, metric):
    """Distances between every query and every reference point (Euclid or angle)."""
    if metric == "l2":
        D = (Q ** 2).sum(1)[:, None] - 2.0 * Q @ R.T + (R ** 2).sum(1)[None, :]
        return np.sqrt(np.maximum(D, 0.0))
    return np.arccos(np.clip(Q @ R.T, -1.0, 1.0))


def brute_force_knn(base, queries, k, metric="l2", q_batch=256, b_chunk=100_000):
    """Exact k nearest neighbors. Returns (ids, dists), each shape (nq, k), sorted ascending.
    Distances are Euclidean (l2) or angles in radians (angular, inputs must be unit norm)."""
    nq = len(queries)
    out_i = np.empty((nq, k), dtype=np.int64)
    out_d = np.empty((nq, k), dtype=np.float32)
    bnorm = (base ** 2).sum(1) if metric == "l2" else None
    for qs in range(0, nq, q_batch):
        Q = queries[qs:qs + q_batch]
        best_d = np.full((len(Q), k), np.inf, dtype=np.float32)
        best_i = np.zeros((len(Q), k), dtype=np.int64)
        qn = (Q ** 2).sum(1)[:, None]
        for bs in range(0, len(base), b_chunk):
            B = base[bs:bs + b_chunk]
            if metric == "l2":
                D = bnorm[bs:bs + b_chunk][None, :] - 2.0 * Q @ B.T + qn
            else:
                D = -(Q @ B.T)
            kk = min(k, D.shape[1])
            idx = np.argpartition(D, kk - 1, axis=1)[:, :kk]
            cd = np.take_along_axis(D, idx, 1)
            all_d = np.concatenate([best_d, cd], axis=1)
            all_i = np.concatenate([best_i, idx + bs], axis=1)
            sel = np.argpartition(all_d, k - 1, axis=1)[:, :k]
            best_d = np.take_along_axis(all_d, sel, 1)
            best_i = np.take_along_axis(all_i, sel, 1)
        order = np.argsort(best_d, axis=1)
        best_d = np.take_along_axis(best_d, order, 1)
        best_i = np.take_along_axis(best_i, order, 1)
        if metric == "l2":
            best_d = np.sqrt(np.maximum(best_d, 0.0))
        else:
            best_d = np.arccos(np.clip(-best_d, -1.0, 1.0))
        out_i[qs:qs + len(Q)], out_d[qs:qs + len(Q)] = best_i, best_d
    return out_i, out_d
