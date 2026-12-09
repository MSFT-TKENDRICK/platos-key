"""Rotation-invariant geometry of representation charts (the numeric side of the knowledge layer).

Every quantity here is a function of Gram matrices only, so it is invariant under orthogonal changes of
chart coordinates (Lean theorem ``CognitiveCore.gram_statistic_rotation_invariant``, T9). Each quantity is
computed two independent ways where possible, so a wrong implementation shows up as a disagreement rather
than as a plausible number:

* Bures-Wasserstein distance from Grams alone (``bures_wasserstein``) versus the orthogonal Procrustes
  optimum from points (``procrustes_distance``). They are equal for equal-width point clouds.
* The Gram-obstruction certificate (Lean ``CognitiveCore.gram_obstruction``, T1) is a lower bound on the
  Procrustes optimum; ``gram_certificate`` returns both so the bound can be checked and its tightness read.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def center(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError("points must be a 2-D array (rows are inputs, columns are chart coordinates)")
    return points - points.mean(axis=0, keepdims=True)


def normalize(points: np.ndarray) -> np.ndarray:
    """Centre rows and scale to unit Frobenius norm, so the Gram has trace one."""
    centred = center(points)
    norm = np.linalg.norm(centred)
    if norm == 0.0:
        raise ValueError("a constant point cloud has no shape")
    return centred / norm


def gram(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ points.T


def _psd_sqrt(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    values = np.clip(values, 0.0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def bures_wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """Bures-Wasserstein distance between PSD matrices, from the matrices alone."""
    root = _psd_sqrt(a)
    middle = root @ b @ root
    values = np.clip(np.linalg.eigvalsh((middle + middle.T) / 2.0), 0.0, None)
    squared = float(np.trace(a) + np.trace(b) - 2.0 * np.sqrt(values).sum())
    return float(np.sqrt(max(squared, 0.0)))


def procrustes_distance(x: np.ndarray, y: np.ndarray) -> float:
    """``min over orthogonal Q of ||x Q - y||_F`` for equal-width clouds, via the nuclear norm of ``xᵀ y``.

    The squared-distance formula subtracts nearly equal quantities for identical shapes. Treat residuals within a
    dimension-scaled float64 rounding margin as zero, since their magnitude is below the resolution of that subtraction.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("procrustes_distance needs point clouds of the same shape")
    nuclear = np.linalg.svd(x.T @ y, compute_uv=False).sum()
    x_norm_squared, y_norm_squared = float((x * x).sum()), float((y * y).sum())
    squared = x_norm_squared + y_norm_squared - 2.0 * nuclear
    roundoff = (
        8.0 * np.finfo(np.float64).eps * max(x.shape) * (x_norm_squared + y_norm_squared + 2.0 * nuclear)
    )
    if squared <= roundoff:
        return 0.0
    return float(np.sqrt(max(squared, 0.0)))


def procrustes_rotation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(x, dtype=np.float64).T @ np.asarray(y, dtype=np.float64))
    return u @ vt


def gram_certificate(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """T1: ``||x xᵀ - y yᵀ||_F / (||x||_F + ||y||_F) <= min_Q ||x Q - y||_F``.

    Returns the certified lower bound, the achieved optimum, and their ratio (tightness in [0, 1]).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    denominator = float(np.linalg.norm(x) + np.linalg.norm(y))
    bound = 0.0 if denominator == 0.0 else float(np.linalg.norm(gram(x) - gram(y))) / denominator
    optimum = procrustes_distance(x, y)
    tightness = 1.0 if optimum == 0.0 else bound / optimum
    return {"bound": bound, "optimum": optimum, "tightness": tightness}


def participation_ratio(points: np.ndarray) -> float:
    """``(sum λ)^2 / sum λ^2`` of the centred covariance spectrum: a soft intrinsic dimension."""
    values = np.linalg.svd(center(points), compute_uv=False) ** 2
    total = values.sum()
    if total == 0.0:
        return 0.0
    return float(total * total / (values * values).sum())


def numerical_rank(points: np.ndarray, rtol: float = 1e-9) -> int:
    values = np.linalg.svd(center(points), compute_uv=False)
    if values.size == 0 or values[0] == 0.0:
        return 0
    return int((values > rtol * values[0]).sum())


def classical_mds(distances: np.ndarray, dims: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Torgerson MDS. Returns coordinates and the full eigenvalue spectrum of the doubly centred matrix; large
    negative eigenvalues mean the distances are far from Euclidean and the embedding is only a chart."""
    distances = np.asarray(distances, dtype=np.float64)
    n = distances.shape[0]
    if distances.shape != (n, n):
        raise ValueError("distances must be square")
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (distances**2) @ j
    values, vectors = np.linalg.eigh((b + b.T) / 2.0)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    kept = np.clip(values[:dims], 0.0, None)
    coords = vectors[:, :dims] * np.sqrt(kept)
    # Fix the sign of each axis so the embedding is deterministic across LAPACK builds.
    for k in range(coords.shape[1]):
        pivot = int(np.argmax(np.abs(coords[:, k])))
        if coords[pivot, k] < 0:
            coords[:, k] = -coords[:, k]
    return coords, values


def distance_matrix(clouds: Sequence[np.ndarray]) -> np.ndarray:
    """Pairwise shape distances (Procrustes on centred, unit-norm clouds = BW on trace-one Grams)."""
    normalized = [normalize(c) for c in clouds]
    n = len(normalized)
    result = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            result[i, j] = result[j, i] = procrustes_distance(normalized[i], normalized[j])
    return result


def loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    lx, ly = np.log(np.asarray(xs, dtype=np.float64)), np.log(np.asarray(ys, dtype=np.float64))
    if lx.size < 2 or np.ptp(lx) == 0.0:
        raise ValueError("a slope needs at least two distinct x values")
    return float(np.polyfit(lx, ly, 1)[0])


def random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q * np.sign(np.diag(r))


__all__ = [
    "bures_wasserstein", "center", "classical_mds", "distance_matrix", "gram", "gram_certificate", "loglog_slope",
    "normalize", "numerical_rank", "participation_ratio", "procrustes_distance", "procrustes_rotation", "random_orthogonal",
]
