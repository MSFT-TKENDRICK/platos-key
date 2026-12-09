"""Geometry snapshot: numeric falsification of the Lean theorems it relies on, and the measurement -> literal rules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cognitive_core.knowledge import geometry as g
from cognitive_core.knowledge import manifold as mf

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence" / "knowledge" / "geometry-snapshot.json"


def _write_run(root: Path, cells: dict[tuple[str, int], list[np.ndarray]], drift: float = 0.1) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for (family, width), clouds in cells.items():
        for seed, base in enumerate(clouds):
            step = drift / np.sqrt(width) * rng.standard_normal(base.shape)
            np.savez(root / f"{family}-{width}-{seed}.npz", base_points=base,
                     **{"full_strong_1_points": base + step, "full_strong_-1_points": base - step})
    return root


@pytest.fixture
def run(tmp_path):
    rng = np.random.default_rng(0)
    anchor = rng.standard_normal((24, 5))
    cells = {}
    for family, offset in (("alpha", 0.0), ("beta", 1.0)):
        for width in (8, 32, 128):
            cells[(family, width)] = [
                anchor + offset * np.sin(anchor) + rng.standard_normal(anchor.shape) / width for _ in range(3)
            ]
    return _write_run(tmp_path / "toy-run", cells)


def test_gram_certificate_never_exceeds_the_achieved_optimum_and_bw_equals_procrustes(run):
    snapshot = g.build_snapshot(run, targets=(512,))
    cert = snapshot["gram_certificate"]
    assert cert["violations"] == 0
    assert cert["exact_gap_witnessed_pairs"] == cert["pairs"] == 153
    # sqrtm on a rank-deficient Gram amplifies rounding to roughly sqrt(machine eps) on its null space.
    assert float(snapshot["distance"]["bw_procrustes_max_abs_gap"]) < 1e-4


def test_rotated_copy_has_no_exact_gap_and_no_gram_literal(tmp_path):
    rng = np.random.default_rng(1)
    base = rng.standard_normal((16, 4))
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    run = _write_run(tmp_path / "rot", {("alpha", 8): [base, base @ q], ("alpha", 16): [base, base @ q]})
    snapshot = g.build_snapshot(run, targets=(64,))
    assert snapshot["seed_dispersion"]["alpha"]["status"].startswith("degenerate")
    assert snapshot["mds"]["trace_positive_share_2d"] is None
    exact = [g._ExactCloud(c) for c in (base, base)]
    assert not g.exact_gram_gap_witness(exact[0], exact[1], 0, 1)
    assert snapshot["gram_certificate"]["exact_gap_witnessed_pairs"] < snapshot["gram_certificate"]["pairs"]
    literals = {lit["literal"] for lit in g.measured_literals(snapshot)}
    assert "gram_gap_positive" not in literals and not any("seed_dispersion" in lit for lit in literals)


def test_trend_rule_shrinks_grows_and_inconclusive():
    widths = (8, 32, 128, 512)
    shrinking = {w: [w ** -0.5, 1.1 * w ** -0.5] for w in widths}
    growing = {w: [w ** 0.3] for w in widths}
    zigzag = {8: [1.0], 32: [1.0], 128: [1.0], 512: [0.2]}
    assert g.trend(shrinking)["shrinks"] and not g.trend(shrinking)["not_shrinks"]
    assert g.trend(growing)["grows"] and g.trend(growing)["not_shrinks"]
    verdict = g.trend(zigzag)
    assert not (verdict["shrinks"] or verdict["not_shrinks"])


def test_two_width_trend_uses_every_cross_seed_slope():
    series = {16: [1.0, 2.0], 64: [0.5, 3.0]}
    slopes = g.robust_slopes(series)
    assert len(slopes) == 4 and min(slopes) < 0 < max(slopes)


def test_extrapolation_band_is_exact_for_a_quadratic_and_unbounded_without_curvature():
    widths = [16, 64, 256, 1024]
    c = 0.07
    logs = np.log(widths)
    values = np.exp(c * (logs - logs[0]) ** 2 - 1.0)
    target = 16384
    band = g.extrapolation_band(widths, values, target)
    truth = c * (np.log(target) - logs[0]) ** 2 - 1.0
    error = abs(truth - float(band["linear_log_prediction"]))
    # f - L = (f''/2)(x-a)(x-b) for a quadratic: the line attains the two-point minimax value exactly.
    assert error == pytest.approx(float(band["interpolant_upper_log"]), rel=1e-5)
    assert float(band["two_point_minimax_lower_log"]) == pytest.approx(error, rel=1e-5)
    assert "two_point_minimax_lower_log" not in g.extrapolation_band(widths[:2], values[:2], target)


def test_extrapolation_band_gates_collinear_and_interior_targets_and_rounds_outward():
    widths = [64, 128, 256]
    collinear = g.extrapolation_band(widths, [w ** -0.5 for w in widths], 1024)
    # float noise in an exact power law must not become a zero-width (falsely certain) bar
    assert collinear["envelope"] == "zero_curvature" and "two_point_minimax_lower_log" not in collinear
    assert "no error bar was established" in collinear["status"]
    for interior in (128, 256):
        assert g.extrapolation_band(widths, [w ** -0.5 for w in widths], interior)["envelope"] == "not_extrapolation"
    values = [0.3, 0.2, 0.17]
    band = g.extrapolation_band(widths, values, 4096)
    assert band["envelope"] == "estimated"
    logs = np.log(widths)
    spread = abs((np.log(4096) - logs[-2]) * (np.log(4096) - logs[-1]))  # the two largest widths
    exact = float(band["curvature"]) / 2 * spread
    assert float(band["two_point_minimax_lower_log"]) <= exact <= float(band["interpolant_upper_log"])
    assert float(band["curvature"]) >= g.curvature_estimate(list(logs), list(np.log(values)))


def test_seed_floor_literals_follow_the_counts():
    base = {"scope": "toy:x", "gram_certificate": {"pairs": 1, "violations": 0, "exact_gap_witnessed_pairs": 1,
                                                   "min_bound": "0.1"},
            "seed_dispersion": {}, "treatment_drift": {}, "cross_family_distance": {},
            "dimension": [{"twonn": "3", "numerical_rank": 2}]}
    floor = {"cross_family_pairs": 4, "certified_above_floor": 0, "certified_below_floor": 4, "measured_above_floor": 4,
             "equal_width": {"a~b@8": {"pairs": 4, "certified_above": 0, "measured_above": 4}}}
    base["gram_certificate"]["seed_floor"] = floor
    literals = {lit["literal"] for lit in g.measured_literals(base)}
    assert {"¬cross_gram_bound_exceeds_seed_floor@*", "cross_procrustes_exceeds_seed_floor@a~b@8"} <= literals
    assert "metric.span_rank_exceeds_intrinsic_estimate" not in literals
    # a pair inside the float margin is neither above nor below, so neither literal is emitted
    floor["certified_below_floor"] = 3
    literals = {lit["literal"] for lit in g.measured_literals(base)}
    assert not {"¬cross_gram_bound_exceeds_seed_floor@*", "cross_gram_bound_exceeds_seed_floor@*"} & literals


def test_committed_snapshot_is_self_consistent():
    snapshot = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert snapshot["schema"] == g.SCHEMA and snapshot["scope"] == "toy:drift-001"
    cert = snapshot["gram_certificate"]
    assert cert["violations"] == 0 and cert["exact_gap_witnessed_pairs"] == cert["pairs"] == 435
    assert len(snapshot["source"]["checkpoints"]) == 30
    assert snapshot["source"]["drift_recomputation_max_abs_gap"] == "0"
    matrix = np.array([[float(v) for v in row] for row in snapshot["distance"]["matrix"]])
    assert np.allclose(matrix, matrix.T) and np.allclose(np.diag(matrix), 0)
    bands = [b for t in snapshot["treatment_drift"].values() for b in t["bands"] if b["curvature"] is not None]
    assert bands
    for band in bands:
        lower, upper = float(band["two_point_minimax_lower_log"]), float(band["interpolant_upper_log"])
        assert lower <= upper and lower == pytest.approx(upper, rel=1e-4)
    literals = {lit["literal"] for lit in g.measured_literals(snapshot)}
    assert "¬seed_dispersion.shrinks_with_width@deep" in literals
    assert "¬cross_gram_bound_exceeds_seed_floor@*" in literals
    assert not any(lit.endswith("@shallow") and "seed_dispersion" in lit for lit in literals)


def test_participation_ratio_and_rank_separate_span_from_intrinsic_dimension():
    t = np.sort(np.random.default_rng(3).uniform(-1, 1, 400))
    curve = np.stack([t ** k for k in range(1, 7)], axis=1)
    assert mf.numerical_rank(curve, rtol=1e-9) == 6
    assert g.twonn_dimension(curve) < 1.5
