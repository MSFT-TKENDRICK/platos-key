"""Fit on paired training rows; compare lifted predictions in recipient units."""

import numpy as np


def basis(rows, method, max_d, seed):
    centered = np.asarray(rows, dtype=np.float64) - np.mean(rows, axis=0, dtype=np.float64)
    if not 0 < max_d <= min(centered.shape[0]-1, centered.shape[1]):
        raise ValueError("width exceeds training or ambient dimension")
    if method == "pca":
        _, s, v = np.linalg.svd(centered, full_matrices=False)
        if s[max_d-1] <= s[0]*max(centered.shape)*np.finfo(float).eps:
            raise ValueError("width exceeds numerical training rank")
        return v[:max_d].T
    if method == "random_projection":
        return haar(centered.shape[1], max_d, seed)
    raise ValueError(method)


def haar(n, d, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, d)))
    return q * np.where(np.diag(r) < 0, -1, 1)


def fit_point(x, y, a, b, d, control="aligned"):
    a, b = a[:, :d], b[:, :d]
    mx, my = x.mean(axis=0, dtype=float), y.mean(axis=0, dtype=float)
    u, v = (x-mx)@a, (y-my)@b
    if min(np.linalg.norm(u), np.linalg.norm(v)) == 0:
        raise ValueError("degenerate projected keys")
    scale = np.linalg.norm(v)/np.linalg.norm(u)
    if control == "random":
        rotation = haar(d, d, 42)
    else:
        if control == "shuffled":
            v = v[np.random.default_rng(42).permutation(len(v))]
        elif control != "aligned":
            raise ValueError(control)
        left, _, right = np.linalg.svd(u.T@v)
        rotation = left@right
    return lambda z: (((z-mx)@a)@rotation*scale)@b.T + my


def row_metrics(pred, actual, train_mean):
    p, y = pred-train_mean, actual-train_mean
    denom = np.linalg.norm(p, axis=1)*np.linalg.norm(y, axis=1)
    dots = (p*y).sum(axis=1)
    cos = np.divide(dots, denom, out=np.zeros_like(dots), where=denom != 0)
    return ((pred-actual)**2).sum(axis=1), (y*y).sum(axis=1), cos
