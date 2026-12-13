"""Measure real recall / candidates / cost / time for an LSH index."""
import numpy as np


def recall_at_k(found, gt):
    k = gt.shape[1]
    hits = sum(int(np.isin(gt[i], found[i]).sum()) for i in range(len(gt)))
    return hits / (len(gt) * k)


def measure(index, Q, gt_ids, k, cost_model, n_tables=None):
    L = n_tables or index.L
    ids, ncand, elapsed = index.search(Q, k, n_tables=L)
    mean_c = float(ncand.mean())
    sel = mean_c / index.n
    return dict(K=index.K, L=L, w=index.w, recall=recall_at_k(ids, gt_ids[:, :k]),
                mean_candidates=mean_c, selectivity=sel,
                measured_cost=cost_model.cost(index.K, L, index.n, sel),
                query_ms=1000.0 * elapsed / len(Q), memory_mb=index.memory_bytes(L) / 1e6)
