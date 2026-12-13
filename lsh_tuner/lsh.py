"""Plain single-probe LSH index: E2LSH (Euclidean) and SimHash (angular).

Each of the L tables stores points sorted by an int64 bucket key built from K hashes,
so a bucket lookup is a binary search (fast and memory-light in numpy)."""
from __future__ import annotations
import time
import numpy as np


class LSHIndex:
    BYTES_PER_ENTRY = 12  # int64 key + int32 point id, per point per table

    def __init__(self, metric, K, L, w=None, seed=0):
        if metric == "l2" and w is None:
            raise ValueError("E2LSH needs bucket width w")
        if metric == "angular" and K > 62:
            raise ValueError("SimHash supports K <= 62")
        self.metric, self.K, self.L, self.w, self.seed = metric, K, L, w, seed

    def _keys(self, X):
        K, L = self.K, self.L
        out = np.empty((len(X), L), dtype=np.int64)
        step = max(256, int(5e7 // (K * L)))
        for s in range(0, len(X), step):
            proj = X[s:s + step] @ self.A
            if self.metric == "l2":
                codes = np.floor((proj + self.b) / self.w).astype(np.int64).reshape(-1, L, K)
                out[s:s + step] = (codes * self.R).sum(axis=2)  # int64 wraparound is intended
            else:
                bits = (proj > 0).reshape(-1, L, K).astype(np.int64)
                out[s:s + step] = (bits << np.arange(K, dtype=np.int64)).sum(axis=2)
        return out

    def build(self, base):
        self.base = np.ascontiguousarray(base, dtype=np.float32)
        self.n, d = self.base.shape
        rng = np.random.default_rng(self.seed)
        self.A = rng.standard_normal((d, self.K * self.L)).astype(np.float32)
        if self.metric == "l2":
            self.b = rng.uniform(0, self.w, self.K * self.L).astype(np.float32)
            self.R = rng.integers(1, 2 ** 61, size=self.K, dtype=np.int64) * 2 + 1
        keys = self._keys(self.base)
        self.order, self.skeys = [], []
        for t in range(self.L):
            o = np.argsort(keys[:, t], kind="stable")
            self.order.append(o.astype(np.int32))
            self.skeys.append(keys[o, t])
        return self

    def memory_bytes(self, n_tables=None):
        return (n_tables or self.L) * self.n * self.BYTES_PER_ENTRY + self.A.nbytes

    def _rerank(self, q, cand, k):
        B = self.base[cand]
        d = ((B - q) ** 2).sum(1) if self.metric == "l2" else -(B @ q)
        kk = min(k, len(cand))
        idx = np.argpartition(d, kk - 1)[:kk]
        return cand[idx[np.argsort(d[idx])]]

    def search(self, Q, k, n_tables=None):
        """Returns (ids (nq,k) padded with -1, candidate counts (nq,), elapsed seconds).
        n_tables lets you evaluate the first L' <= L tables of one built index."""
        L = n_tables or self.L
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        qk = self._keys(Q)[:, :L]
        ids = -np.ones((len(Q), k), dtype=np.int64)
        ncand = np.zeros(len(Q), dtype=np.int64)
        t0 = time.perf_counter()
        for i in range(len(Q)):
            parts = []
            for t in range(L):
                sk = self.skeys[t]
                lo = np.searchsorted(sk, qk[i, t], "left")
                hi = np.searchsorted(sk, qk[i, t], "right")
                if hi > lo:
                    parts.append(self.order[t][lo:hi])
            if not parts:
                continue
            cand = np.unique(np.concatenate(parts))
            ncand[i] = len(cand)
            top = self._rerank(Q[i], cand, k)
            ids[i, :len(top)] = top
        return ids, ncand, time.perf_counter() - t0
