"""Geometry snapshot: the measured manifold layer the knowledge graph cites.

Every checkpoint's 128 registered query points (chart coordinates) are reduced to a point in shape space:
centred, unit-norm clouds modulo rotations. On that space the Procrustes distance equals the Bures-Wasserstein
distance between trace-one Gram matrices, and both are computed so they check each other. From the distances
the snapshot derives:

* a classical-MDS chart of all checkpoints (with the eigenvalue spectrum, so non-Euclidean distortion is visible);
* per-family trajectories of seed dispersion, treatment drift and centroid position against width;
* the T1 Gram certificate against the achieved Procrustes optimum for every pair (a numeric falsification test
  of the Lean theorem: any pair with bound > optimum would be a counterexample);
* soft (participation ratio), linear (numerical rank) and local (TwoNN) dimension per checkpoint, so span and
  intrinsic dimension can be compared (T-dim, moment curve);
* extrapolation bands for each width trend in log-log coordinates, from the two largest observed widths ``a < b``
  and a target ``x > b``: the two-point minimax error is exactly ``(M/2)(x-a)(x-b)`` (Lean
  ``extrapolation_minimax_exact``: every predictor that sees only the values at ``a`` and ``b`` errs by at least this
  on some admissible curve, and the straight line errs by at most this on every admissible curve), so the lower and
  upper log bounds coincide. ``M`` is estimated as twice the largest second divided difference. For a noiseless C^2
  curve the estimate never exceeds the true ``sup |f''|`` over the observed widths, so the band is a floor if the
  curvature prior holds with that estimate, and an underestimate otherwise; noise in the per-width means can
  inflate the estimate. It is a deterministic minimax envelope over the prior class, not a probabilistic error bar.
  Predictors that use more widths, or no curvature prior at all, are covered by T3 (``scale_law_nonidentifiable``)
  instead.

Trend predicates are defined with an explicit threshold and robustness rule so that measurements map to
literals mechanically (see ``trend``). All numbers are written as decimal strings for canonical JSON.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import manifold as mf

SCHEMA = "knowledge.geometry-snapshot/1"
TREND_THRESHOLD = 0.05
_NAME = re.compile(r"^(?P<family>[a-z]+)-(?P<width>\d+)-(?P<seed>\d+)\.npz$")


def dec(value: float, digits: int = 6) -> str:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"non-finite value {value!r} cannot be recorded")
    text = format(value, f".{digits}g")
    return "0" if text in ("-0", "0") else text


def dec_directed(value: float | Decimal, up: bool, digits: int = 6) -> str:
    """``value`` to ``digits`` significant digits, rounded toward +inf (``up``) or -inf: the displayed bound is
    never tighter than the exact one."""
    exact = value if isinstance(value, Decimal) else Decimal(float(value))
    if not exact.is_finite():
        raise ValueError(f"non-finite value {value!r} cannot be recorded")
    if exact == 0:
        return "0"
    step = Decimal(1).scaleb(exact.adjusted() - digits + 1)
    rounded = exact.quantize(step, rounding=ROUND_CEILING if up else ROUND_FLOOR)
    text = format(rounded.normalize(), "f") if -5 <= rounded.adjusted() < digits else format(rounded.normalize(), "e")
    return "0" if text in ("-0", "0") else text


@dataclass(frozen=True)
class Checkpoint:
    id: str
    family: str
    width: int
    seed: int
    sha256: str
    base: np.ndarray
    drift_rms: float


def load_run(run_dir: Path, *, arm: str = "full", level: str = "strong") -> list[Checkpoint]:
    run_dir = Path(run_dir)
    checkpoints = []
    for path in sorted(run_dir.glob("*.npz")):
        match = _NAME.match(path.name)
        if not match:
            continue
        data = np.load(path)
        plus, minus = data[f"{arm}_{level}_1_points"], data[f"{arm}_{level}_-1_points"]
        checkpoints.append(Checkpoint(
            id=path.stem, family=match["family"], width=int(match["width"]), seed=int(match["seed"]),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), base=np.asarray(data["base_points"], dtype=np.float64),
            drift_rms=float(np.sqrt(np.mean(np.square(plus - minus)))),
        ))
    if not checkpoints:
        raise ValueError(f"no <family>-<width>-<seed>.npz checkpoints in {run_dir}")
    checkpoints.sort(key=lambda c: (c.family, c.width, c.seed))
    return checkpoints


def twonn_dimension(points: np.ndarray) -> float:
    """TwoNN maximum-likelihood intrinsic dimension (Facco et al. 2017) from nearest-neighbour distance ratios."""
    points = np.asarray(points, dtype=np.float64)
    squared = ((points[:, None, :] - points[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(squared, np.inf)
    nearest = np.sqrt(np.sort(squared, axis=1)[:, :2])
    keep = nearest[:, 0] > 0
    ratios = nearest[keep, 1] / nearest[keep, 0]
    logs = np.log(ratios[ratios > 1.0])
    if logs.size == 0:
        raise ValueError("TwoNN needs points with distinct nearest neighbours")
    return float(logs.size / logs.sum())


def robust_slopes(series: dict[int, list[float]]) -> list[float]:
    """Log-log slopes that a trend must survive.

    With three or more widths: the slope of per-width means with each width left out in turn, plus the full fit.
    With exactly two widths: the slope between every pair of per-seed values (one at each width).
    """
    widths = sorted(series)
    if len(widths) < 2:
        raise ValueError("a width trend needs at least two widths")
    if len(widths) == 2:
        (a, b) = widths
        return [mf.loglog_slope([a, b], [ya, yb]) for ya in series[a] for yb in series[b]]
    means = [float(np.mean(series[w])) for w in widths]
    slopes = [mf.loglog_slope(widths, means)]
    for drop in range(len(widths)):
        xs = [w for i, w in enumerate(widths) if i != drop]
        ys = [m for i, m in enumerate(means) if i != drop]
        slopes.append(mf.loglog_slope(xs, ys))
    return slopes


def trend(series: dict[int, list[float]], threshold: float = TREND_THRESHOLD) -> dict:
    """``shrinks`` iff every robust slope is <= -threshold; ``not_shrinks`` iff every one is > -threshold;
    ``grows``/``not_grows`` symmetrically; anything else is inconclusive (no literal is asserted). A series with a
    non-positive value has no log-log slope and is reported as degenerate, asserting nothing."""
    widths = sorted(series)
    if any(v <= 0 for w in widths for v in series[w]):
        return {
            "widths": widths, "means": [dec(np.mean(series[w])) for w in widths], "n": [len(series[w]) for w in widths],
            "status": "degenerate: a non-positive value has no log-log slope", "threshold": dec(threshold),
            "shrinks": False, "not_shrinks": False, "grows": False, "not_grows": False,
        }
    slopes = robust_slopes(series)
    return {
        "widths": widths,
        "means": [dec(np.mean(series[w])) for w in widths],
        "n": [len(series[w]) for w in widths],
        "slope": dec(slopes[0] if len(widths) > 2 else mf.loglog_slope(widths, [np.mean(series[w]) for w in widths])),
        "robust_min": dec(min(slopes)),
        "robust_max": dec(max(slopes)),
        "threshold": dec(threshold),
        "shrinks": all(s <= -threshold for s in slopes),
        "not_shrinks": all(s > -threshold for s in slopes),
        "grows": all(s >= threshold for s in slopes),
        "not_grows": all(s < threshold for s in slopes),
    }


def curvature_estimate(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """``max |f''|`` estimated as ``2 max |f[x_i, x_{i+1}, x_{i+2}]|``; ``None`` with fewer than three points."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    if xs.size < 3:
        return None
    first = np.diff(ys) / np.diff(xs)
    second = np.diff(first) / (xs[2:] - xs[:-2])
    return float(2.0 * np.abs(second).max())


def curvature_tolerance(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Below this, an estimated curvature is indistinguishable from float rounding of collinear points (a generous
    multiple of the error a second divided difference picks up from rounding ``ys``)."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    scale = max(1.0, float(np.abs(ys).max()))
    return 1e3 * float(np.finfo(np.float64).eps) * scale / float(np.diff(xs).min()) ** 2


def extrapolation_band(widths: Sequence[int], values: Sequence[float], target: int) -> dict:
    """Bands for log(value) at log(target), from the two largest observed widths (a, b)."""
    xs = np.log(np.asarray(widths, dtype=np.float64))
    ys = np.log(np.asarray(values, dtype=np.float64))
    x, a, b = float(np.log(target)), float(xs[-2]), float(xs[-1])
    linear = ys[-2] + (ys[-1] - ys[-2]) * (x - a) / (b - a)
    curvature = curvature_estimate(xs, ys)
    result = {"target_width": target, "linear_log_prediction": dec(linear), "prediction": dec(np.exp(linear))}
    if target <= max(widths):
        result.update({"curvature": None, "envelope": "not_extrapolation",
                       "status": ("not_extrapolation: the target is not beyond the largest observed width, so the two-point "
                                  "extrapolation band does not apply and no error bar was established")})
        return result
    if curvature is None:
        result.update({"curvature": None, "envelope": "not_estimated",
                       "status": ("not_estimated: fewer than three widths, so no curvature estimate, no envelope and no error "
                                  "bar was established; T3b none (no finite bar) applies only if the admissible curves have "
                                  "unbounded curvature")})
        return result
    if curvature <= curvature_tolerance(xs, ys):
        result.update({"curvature": dec(curvature), "envelope": "zero_curvature",
                       "status": ("zero_curvature: the observed log-log points are collinear up to float rounding, and a "
                                  "zero-width band would say nothing about curvature through the target; no error bar was "
                                  "established, and T3b none applies only if the admissible curves have unbounded curvature")})
        return result
    spread = Decimal(abs((x - a) * (x - b)))
    shown_m = dec_directed(curvature, up=True)
    with localcontext() as ctx:
        ctx.prec = 60
        exact = Decimal(shown_m) / 2 * spread
    result.update({
        "curvature": shown_m,
        "envelope": "estimated",
        "two_point_minimax_lower_log": dec_directed(exact, up=False),
        "interpolant_upper_log": dec_directed(exact, up=True),
        "status": ("two-point minimax envelope under the estimated curvature prior, taking M as shown (the estimate rounded "
                   "up): the exact lower and upper values are equal (Lean extrapolation_minimax_exact) and are displayed "
                   "rounded outward; it understates the risk if the true curvature through the target is larger"),
    })
    return result


def _pairs(ids: Iterable[int]) -> list[tuple[int, int]]:
    return list(itertools.combinations(sorted(ids), 2))


class _ExactCloud:
    """A centred cloud in exact rationals (every float is a dyadic rational), with its exact squared norm."""

    def __init__(self, points: np.ndarray) -> None:
        rows = [[Fraction(float(v)) for v in row] for row in np.asarray(points, dtype=np.float64)]
        n = len(rows)
        means = [sum(col, Fraction(0)) / n for col in zip(*rows)]
        self.rows = [[v - m for v, m in zip(row, means)] for row in rows]
        self.norm_sq = sum((v * v for row in self.rows for v in row), Fraction(0))

    def gram(self, r: int, c: int) -> Fraction:
        return sum((x * y for x, y in zip(self.rows[r], self.rows[c])), Fraction(0))


def exact_gram_gap_witness(a: "_ExactCloud", b: "_ExactCloud", r: int, c: int) -> bool:
    """True iff entry (r, c) of the trace-normalised Gram matrices of the stored clouds differs, in exact arithmetic.
    One such entry proves the Gram gap is nonzero, hence (T1 ``no_rotation_of_gram_gap``) that no orthogonal Q,
    after centring and scaling, maps one stored cloud onto the other."""
    return a.gram(r, c) * b.norm_sq != b.gram(r, c) * a.norm_sq


FLOAT_MARGIN_REL, FLOAT_MARGIN_ABS = 1e-9, 1e-12


def _clearly_above(x: float, y: float) -> bool:
    """x > y by more than a rounding margin (relative 1e-9 plus absolute 1e-12), far above float64 error here."""
    return x - y > FLOAT_MARGIN_REL * max(abs(x), abs(y)) + FLOAT_MARGIN_ABS


def build_snapshot(run_dir: Path, *, targets: Sequence[int] = (4096, 16384)) -> dict:
    run_dir = Path(run_dir)
    checkpoints = load_run(run_dir)
    clouds = [mf.normalize(c.base) for c in checkpoints]
    distances = mf.distance_matrix([c.base for c in checkpoints])
    bw_gap = max(
        abs(mf.bures_wasserstein(mf.gram(clouds[i]), mf.gram(clouds[j])) - distances[i, j])
        for i, j in _pairs(range(len(clouds)))
    )
    coords, spectrum = mf.classical_mds(distances, dims=2)
    positive_spectrum = spectrum.clip(0)
    positive_trace = positive_spectrum.sum()

    certificates = [mf.gram_certificate(clouds[i], clouds[j]) for i, j in _pairs(range(len(clouds)))]
    bounds = np.array([c["bound"] for c in certificates])
    tightness = np.array([c["tightness"] for c in certificates])
    violations = sum(c["bound"] > c["optimum"] * (1 + 1e-9) + 1e-12 for c in certificates)
    exact = [_ExactCloud(c.base) for c in checkpoints]
    exact_witnessed = 0
    for i, j in _pairs(range(len(clouds))):
        diff = np.abs(clouds[i] @ clouds[i].T - clouds[j] @ clouds[j].T)
        r, c = np.unravel_index(int(np.argmax(diff)), diff.shape)
        exact_witnessed += exact_gram_gap_witness(exact[i], exact[j], int(r), int(c))

    index = {c.id: i for i, c in enumerate(checkpoints)}
    families = sorted({c.family for c in checkpoints})
    by = {(c.family, c.width): [x for x in checkpoints if x.family == c.family and x.width == c.width] for c in checkpoints}

    pair_cert = dict(zip(_pairs(range(len(clouds))), certificates))
    cell_floor: dict[tuple[str, int], float] = {}
    for (i, j), cert in pair_cert.items():
        a, b = checkpoints[i], checkpoints[j]
        if (a.family, a.width) == (b.family, b.width):
            cell_floor[(a.family, a.width)] = max(cell_floor.get((a.family, a.width), 0.0), cert["optimum"])
    cross_rows = []
    for (i, j), cert in pair_cert.items():
        a, b = checkpoints[i], checkpoints[j]
        if a.family == b.family or (a.family, a.width) not in cell_floor or (b.family, b.width) not in cell_floor:
            continue
        floor = max(cell_floor[(a.family, a.width)], cell_floor[(b.family, b.width)])
        cross_rows.append((a, b, cert, floor))
    floor_table = {}
    for a, b, cert, floor in cross_rows:
        (x, y) = sorted([(a.family, a.width), (b.family, b.width)])
        if x[1] == y[1]:
            entry = floor_table.setdefault(f"{x[0]}~{y[0]}@{x[1]}",
                                           {"pairs": 0, "certified_above": 0, "measured_above": 0, "measured_below": 0})
            entry["pairs"] += 1
            entry["certified_above"] += int(_clearly_above(cert["bound"], floor))
            entry["measured_above"] += int(_clearly_above(cert["optimum"], floor))
            entry["measured_below"] += int(_clearly_above(floor, cert["optimum"]))

    dispersion, drift, trajectories = {}, {}, {}
    for family in families:
        widths = sorted({w for f, w in by if f == family})
        disp = {w: [distances[index[a.id], index[b.id]] for a, b in itertools.combinations(by[(family, w)], 2)]
                for w in widths}
        disp = {w: v for w, v in disp.items() if v}
        if len(disp) >= 2:
            dispersion[family] = trend(disp)
            if "status" not in dispersion[family]:
                dispersion[family]["bands"] = [
                    extrapolation_band(sorted(disp), [np.mean(disp[w]) for w in sorted(disp)], t) for t in targets
                ]
        series = {w: [c.drift_rms for c in by[(family, w)]] for w in widths}
        drift[family] = trend(series)
        if "status" not in drift[family]:
            drift[family]["bands"] = [extrapolation_band(widths, [np.mean(series[w]) for w in widths], t) for t in targets]
        trajectories[family] = [
            {"width": w, "centroid": [dec(v) for v in coords[[index[c.id] for c in by[(family, w)]]].mean(axis=0)]}
            for w in widths
        ]

    cross = {}
    for f1, f2 in itertools.combinations(families, 2):
        shared = sorted({w for f, w in by if f == f1} & {w for f, w in by if f == f2})
        if len(shared) >= 2:
            series = {w: [distances[index[a.id], index[b.id]] for a in by[(f1, w)] for b in by[(f2, w)]] for w in shared}
            cross[f"{f1}~{f2}"] = trend(series)

    dims = []
    for c, cloud in zip(checkpoints, clouds):
        dims.append({
            "id": c.id, "participation_ratio": dec(mf.participation_ratio(c.base)),
            "numerical_rank": mf.numerical_rank(c.base, rtol=1e-6), "twonn": dec(twonn_dimension(cloud)),
            "ambient": int(c.base.shape[1]),
        })

    results_path = run_dir / "results.json"
    reference_gap = None
    if results_path.is_file():
        reference = {(t["id"], t["level"]): t["opposite_reward_point_rms"]
                     for t in json.loads(results_path.read_text(encoding="utf-8"))["treatments"] if t["arm"] == "full"}
        gaps = [abs(reference[(c.id, "strong")] - c.drift_rms) for c in checkpoints if (c.id, "strong") in reference]
        reference_gap = dec(max(gaps)) if gaps else None

    return {
        "schema": SCHEMA,
        "scope": f"toy:{run_dir.name}",
        "source": {
            "run": run_dir.name,
            "checkpoints": {c.id: c.sha256 for c in checkpoints},
            "results_sha256": hashlib.sha256(results_path.read_bytes()).hexdigest() if results_path.is_file() else None,
            "drift_definition": "RMS over 128 queries x 24 chart coordinates of (full_strong_+1 - full_strong_-1) points",
            "drift_recomputation_max_abs_gap": reference_gap,
        },
        "checkpoints": [
            {"id": c.id, "family": c.family, "width": c.width, "seed": c.seed, "drift_rms": dec(c.drift_rms),
             "mds": [dec(v) for v in coords[i]]}
            for i, c in enumerate(checkpoints)
        ],
        "distance": {
            "definition": "Procrustes distance between centred unit-norm base clouds = Bures-Wasserstein on trace-one Grams",
            "ids": [c.id for c in checkpoints],
            "matrix": [[dec(v) for v in row] for row in distances],
            "bw_procrustes_max_abs_gap": dec(bw_gap),
        },
        "mds": {"top_eigenvalues": [dec(v) for v in spectrum[:4]], "most_negative": dec(spectrum.min()),
                "trace_positive_share_2d": (
                    None if positive_trace == 0.0 else dec(positive_spectrum[:2].sum() / positive_trace)
                )},
        "gram_certificate": {
            "pairs": len(certificates), "all_bounds_positive": bool((bounds > 0).all()), "violations": int(violations),
            "exact_gap_witnessed_pairs": int(exact_witnessed),
            "exact_gap_definition": ("pairs whose largest float Gram-gap entry is re-computed in exact rational "
                                     "arithmetic from the stored float32/64 points (centred, trace-normalised) and is nonzero"),
            "min_bound": dec(bounds.min()), "tightness_min": dec(tightness.min()),
            "tightness_median": dec(np.median(tightness)), "tightness_max": dec(tightness.max()),
            "seed_floor": {
                "definition": ("cell floor = largest achieved Procrustes residual between two seeds of one family and "
                               "width; a cross-family pair is compared with the larger floor of its two cells. "
                               "'certified' uses the Gram certificate (a Lean-backed lower bound on every rotation's "
                               "residual); 'measured' uses the float SVD optimum, which is not certified. "
                               "Every comparison needs a margin of 1e-9 relative plus 1e-12 absolute, so a count "
                               "never rests on a float tie; pairs inside the margin count as neither above nor below"),
                "cells": {f"{f}@{w}": dec(v) for (f, w), v in sorted(cell_floor.items())},
                "cross_family_pairs": len(cross_rows),
                "certified_above_floor": sum(int(_clearly_above(c["bound"], fl)) for _, _, c, fl in cross_rows),
                "certified_below_floor": sum(int(_clearly_above(fl, c["bound"])) for _, _, c, fl in cross_rows),
                "measured_above_floor": sum(int(_clearly_above(c["optimum"], fl)) for _, _, c, fl in cross_rows),
                "equal_width": {k: floor_table[k] for k in sorted(floor_table)},
            },
        },
        "dimension": dims,
        "seed_dispersion": dispersion,
        "treatment_drift": drift,
        "cross_family_distance": cross,
        "trajectories": trajectories,
    }


def write_snapshot(snapshot: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def measured_literals(snapshot: dict) -> list[dict]:
    """Literals the snapshot establishes, each with a JSON pointer to its evidence. Inconclusive trends assert nothing."""
    literals: list[dict] = []

    def add(literal: str, pointer: str, detail: str) -> None:
        literals.append({"literal": literal, "scope": snapshot["scope"], "evidence": pointer, "detail": detail})

    cert = snapshot["gram_certificate"]
    if cert["violations"] == 0 and cert.get("exact_gap_witnessed_pairs") == cert["pairs"]:
        add("gram_gap_positive", "/gram_certificate",
            f"all {cert['pairs']} checkpoint pairs have an exactly nonzero Gram-gap entry (float certificate min "
            f"{cert['min_bound']})")
    for family, t in snapshot["seed_dispersion"].items():
        if t["shrinks"]:
            add(f"seed_dispersion.shrinks_with_width@{family}", f"/seed_dispersion/{family}", f"robust slopes <= -{t['threshold']}")
        elif t["not_shrinks"]:
            add(f"¬seed_dispersion.shrinks_with_width@{family}", f"/seed_dispersion/{family}",
                f"robust slopes in [{t['robust_min']}, {t['robust_max']}]")
    for family, t in snapshot["treatment_drift"].items():
        if t["shrinks"]:
            add(f"treatment_drift.shrinks_with_width@{family}", f"/treatment_drift/{family}", f"robust slopes <= -{t['threshold']}")
        elif t["not_shrinks"]:
            add(f"¬treatment_drift.shrinks_with_width@{family}", f"/treatment_drift/{family}",
                f"robust slopes in [{t['robust_min']}, {t['robust_max']}]")
    for pair, t in snapshot["cross_family_distance"].items():
        if t["shrinks"]:
            add(f"cross_family.distance_shrinks_with_width@{pair}", f"/cross_family_distance/{pair}", "robust decrease")
        elif t["not_shrinks"]:
            add(f"¬cross_family.distance_shrinks_with_width@{pair}", f"/cross_family_distance/{pair}",
                f"robust slopes in [{t['robust_min']}, {t['robust_max']}]")
    twonn = [float(d["twonn"]) for d in snapshot["dimension"]]
    ranks = [d["numerical_rank"] for d in snapshot["dimension"]]
    if min(ranks) > max(twonn):
        add("metric.span_rank_exceeds_intrinsic_estimate", "/dimension",
            f"numerical rank >= {min(ranks)} while TwoNN <= {dec(max(twonn), 3)} for every checkpoint")
    floor = cert["seed_floor"]
    if floor["cross_family_pairs"]:
        if floor["certified_above_floor"] == floor["cross_family_pairs"]:
            add("cross_gram_bound_exceeds_seed_floor@*", "/gram_certificate/seed_floor",
                "every cross-family Gram certificate exceeds its cell-matched seed floor")
        elif floor.get("certified_below_floor") == floor["cross_family_pairs"]:
            add("¬cross_gram_bound_exceeds_seed_floor@*", "/gram_certificate/seed_floor",
                f"all {floor['cross_family_pairs']} cross-family certificates fall below the cell-matched seed floor "
                "by more than the float margin")
    for key, row in floor["equal_width"].items():
        pointer = f"/gram_certificate/seed_floor/equal_width/{key}"
        if row["measured_above"] == row["pairs"]:
            add(f"cross_procrustes_exceeds_seed_floor@{key}", pointer,
                f"all {row['pairs']} float Procrustes optima exceed the seed floor (uncertified)")
        elif row.get("measured_below") == row["pairs"]:
            add(f"¬cross_procrustes_exceeds_seed_floor@{key}", pointer,
                f"all {row['pairs']} float Procrustes optima fall below the seed floor by more than the float margin")
    return literals


__all__ = [
    "SCHEMA", "TREND_THRESHOLD", "Checkpoint", "build_snapshot", "curvature_estimate", "dec", "extrapolation_band",
    "load_run", "measured_literals", "robust_slopes", "trend", "twonn_dimension", "write_snapshot",
]
