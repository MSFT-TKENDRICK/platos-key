import numpy as np
import pytest

import portfolio as pf

RUBRIC = {
    "criteria": {k: {"weight": w} for k, w in (
        ("frontier_value", .25), ("signal_quality", .20), ("prior_plausibility", .15), ("generality", .15),
        ("time_to_signal", .10), ("formalizability", .10), ("confound_resistance", .05))},
    "gates": {"frontier_value_min": 3, "signal_quality_min": 3, "prior_plausibility_min": 2,
              "weighted_quality_min": 3.2},
}


def hyp(*scores):
    return {"rubric": {k: [s, ""] for k, s in zip(RUBRIC["criteria"], scores)}}


def unit(*v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_low_value_orthogonal_direction_is_gated_out_before_geometry():
    novel_but_weak = pf.rubric_scores(hyp(2, 5, 5, 5, 5, 5, 5), RUBRIC)
    strong = pf.rubric_scores(hyp(4, 4, 4, 4, 4, 4, 4), RUBRIC)
    assert novel_but_weak["gate_failures"] == ["frontier_value"]
    assert strong["gate_failures"] == []


def test_near_duplicate_becomes_subbranch_of_its_nearest_parent():
    a, dup, b = unit(1, 0, 0), unit(1, .1, 0), unit(0, 0, 1)
    space = np.stack([a, dup, b])
    chosen, _, deferred, _ = pf.select(["A", "A2", "B"], np.array([4.0, 3.9, 3.5]), [space])
    assert sorted(chosen) == [0, 2]
    assert deferred["A2"]["parent"] == "A"
    assert deferred["A2"]["reason"] == "novelty below threshold"


def test_quality_breaks_ties_between_equally_novel_directions():
    space = np.eye(3)
    prereg = dict(pf.PREREG, max_top_level=1)
    chosen, _, deferred, _ = pf.select(["lo", "hi", "mid"], np.array([3.3, 4.5, 3.8]), [space], prereg)
    assert chosen == [1]
    assert deferred["lo"]["reason"] == "top-level budget"


def test_novelty_must_hold_in_every_model_space():
    m1 = np.stack([unit(1, 0), unit(0, 1)])
    m2 = np.stack([unit(1, 0), unit(1, .05)])
    chosen, _, deferred, _ = pf.select(["X", "Y"], np.array([4.0, 4.0]), [m1, m2])
    assert chosen == [0]
    assert "Y" in deferred


def test_selected_axes_are_exactly_orthogonal_and_span_novelty_respected():
    rng = np.random.default_rng(0)
    space = rng.normal(size=(10, 32))
    space /= np.linalg.norm(space, axis=1, keepdims=True)
    chosen, trace, _, _ = pf.select([str(i) for i in range(10)], np.full(10, 4.0), [space])
    a = pf.axes(list(space[chosen]))
    assert np.allclose(a @ a.T, np.eye(len(chosen)), atol=1e-12)
    assert all(t["novelty"] >= pf.PREREG["novelty_min"] for t in trace)


def test_subcampaign_children_are_orthogonal_in_parent_residual_subspace():
    parent = unit(1, 0, 0, 0)
    kids = [unit(1, 1, 0, 0), unit(1, 1.05, 0, 0), unit(1, 0, 1, 0)]
    chosen, _, deferred, _ = pf.subcampaign(parent, kids, ["k1", "k1b", "k2"], [4, 3.8, 3.6])
    assert sorted(chosen) == [0, 2]
    assert deferred["k1b"]["parent"] == "k1"


def test_effect_redundancy_flags_parallel_empirical_effects_only():
    flagged = pf.effect_redundancy({"A": [1, 0, 2], "B": [2, 0, 4.1], "C": [0, 3, 0]})
    assert [(x, y) for x, y, _ in flagged] == [("A", "B")]


def test_domain_centering_removes_shared_topic_component():
    rng = np.random.default_rng(1)
    topic = rng.normal(size=64) * 5
    bg = rng.normal(size=(30, 64))
    dom = rng.normal(size=(20, 64)) + topic
    cands = rng.normal(size=(8, 64)) + topic
    generic = pf.all_but_the_top(cands, bg, 2)
    both = pf.all_but_the_top(cands, bg, 2, dom)
    iu = np.triu_indices(8, 1)
    assert (generic @ generic.T)[iu].mean() > 0.5
    assert abs((both @ both.T)[iu].mean()) < 0.2


def test_blind_median_overrules_a_single_inflated_author_score():
    author = hyp(5, 3, 2, 4, 3, 2, 2)["rubric"]
    a, b = hyp(2, 3, 2, 3, 3, 2, 2)["rubric"], hyp(3, 2, 2, 3, 3, 2, 2)["rubric"]
    agg, flags = pf.aggregate_scores(author, [a, b], RUBRIC["criteria"])
    assert agg["frontier_value"] == 3 and agg["signal_quality"] == 3
    assert flags == {"frontier_value": [5, 2, 3]}
    assert pf.rubric_scores({}, RUBRIC, agg)["gate_failures"] == ["weighted_quality"]


def test_pool_centering_removes_topic_and_reference_pcs():
    rng = np.random.default_rng(2)
    topic = rng.normal(size=64) * 5
    bg = rng.normal(size=(30, 64))
    cands = rng.normal(size=(8, 64)) + topic
    paras = cands + rng.normal(size=(8, 64)) * .3
    pool = np.vstack([cands, paras])
    c = pf.pool_mean_ref_pcs(cands, pool, bg, 2)
    _, _, vt = np.linalg.svd(bg - bg.mean(0), full_matrices=False)
    iu = np.triu_indices(8, 1)
    assert abs((c @ c.T)[iu].mean()) < 0.2
    assert np.allclose(c @ vt[:2].T, 0, atol=1e-10)
    p = pf.pool_mean_ref_pcs(paras, pool, bg, 2)
    assert (np.argmax(p @ c.T, axis=1) == np.arange(8)).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
