"""Single-hash collision probabilities and the K/L amplification formulas."""
import numpy as np
from scipy.stats import norm


def p_e2lsh(d, w):
    """Collision probability of one E2LSH hash (Gaussian projection, bucket width w)
    for two points at Euclidean distance d (Datar et al., 2004)."""
    d = np.maximum(np.asarray(d, dtype=np.float64), 1e-12)
    t = w / d
    return (1.0 - 2.0 * norm.cdf(-t)
            - (2.0 / (np.sqrt(2.0 * np.pi) * t)) * (1.0 - np.exp(-t * t / 2.0)))


def p_simhash(theta):
    """Collision probability of one SimHash bit for two vectors at angle theta."""
    theta = np.clip(np.asarray(theta, dtype=np.float64), 0.0, np.pi)
    return 1.0 - theta / np.pi


def p_collision(metric, d, w=None):
    if metric == "l2":
        if w is None:
            raise ValueError("E2LSH needs a bucket width w")
        return p_e2lsh(d, w)
    if metric == "angular":
        return p_simhash(d)
    raise ValueError(f"unknown metric {metric!r}")


def p_found(p, K, L):
    """P(found in at least one of L tables) = 1 - (1 - p^K)^L, computed stably."""
    pk = np.clip(np.power(p, K), 0.0, 1.0 - 1e-12)
    return -np.expm1(L * np.log1p(-pk))
