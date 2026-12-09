"""Reasoning over the knowledge corpus: pinned verdicts, validation, proof-status binding, and numeric non-vacuity checks."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from cognitive_core.knowledge import corpus as C
from cognitive_core.knowledge import logic as L


@pytest.fixture(scope="module")
def corpus():
    return C.load(lean_root=C.default_lean_root())


@pytest.fixture(scope="module")
def measurements():
    return C.load_measurements()


@pytest.fixture(scope="module")
def verdicts(corpus, measurements):
    return {v.hypothesis: v for v in L.evaluate_all(corpus, measurements)}


# hypothesis -> (status, strength, pruning)
EXPECTED = {
    "H.msp_dimension_fill": ("DEAD", "formal", "a_priori"),
    "H.msp_dimension_fill_dense_compact": ("DEAD", "formal", "a_priori"),
    # Density alone (no compact domain) is not excluded by the Lean lemmas: only a measurement can decide it.
    "H.msp_dimension_fill_dense_unbounded": ("KILLABLE_BY", None, None),
    # The ReLU route rests on an informal step (piecewise-linear => locally Lipschitz), so it argues but never prunes.
    "H.msp_dimension_fill_relu": ("ARGUED", "informal", None),
    "H.msp_dimension_gain": ("DEAD", "formal", "a_priori"),
    "H.msp_more_states": ("DEAD", "formal", "a_priori"),
    "H.linear_writer_rank": ("DEAD", "formal", "a_priori"),
    "H.affine_writer_rank": ("POSSIBLE", "formal", None),
    "H.context_free_donor_pairs": ("POSSIBLE", "formal", None),
    "H.context_blind_donor_pairs": ("DEAD", "formal", "a_priori"),
    "H.additive_context": ("DEAD", "formal", "a_priori"),
    "H.additive_context_downstream": ("POSSIBLE", "formal", None),
    "H.span_lossless_chart": ("DEAD", "formal", "a_priori"),
    "H.cka_identity": ("DEAD", "formal", "a_priori"),
    # Equal centred Grams do give an orthogonal equivalence (R.gram_orth), but that step is argued, not formalised.
    "H.cka_equal_up_to_orthogonal": ("ARGUED", "informal", None),
    "H.cka_detects_rotation": ("DEAD", "formal", "a_priori"),
    "H.span_rank_as_usage": ("DEAD", "formal", "a_priori"),
    # Held-out probe accuracy is not decided by any theorem here; only in-sample fit is (probe_fit_semantics).
    "H.probe_accuracy_semantics": ("KILLABLE_BY", None, None),
    "H.probe_fit_semantics": ("DEAD", "formal", "conditional"),
    "H.few_probes_identify": ("DEAD", "formal", "a_priori"),
    "H.scale_rule_from_few_sizes": ("DEAD", "formal", "a_priori"),
    "H.error_bars_without_prior": ("DEAD", "formal", "a_priori"),
    "H.no_rule_no_error_bar": ("SUPPORTED", "formal", None),
    "H.better_two_point_extrapolator": ("DEAD", "formal", "a_priori"),
    "H.no_rule_random_guess": ("KILLABLE_BY", None, None),
    "H.no_rule_random_guess_extrapolation": ("ARGUED", "informal", None),
    "H.drift_power_law": ("DEAD", "formal", "conditional"),
    "H.exact_rotation": ("REFUTED", "empirical", None),
    "H.rotation_plato_key": ("ARGUED", "informal", None),
    "H.rl_variability_smaller_models": ("SUPPORTED", "empirical", None),
    "H.seed_convergence": ("REFUTED", "empirical", None),
    "H.cross_family_convergence": ("REFUTED", "empirical", None),
    "H.span_vs_intrinsic_toy": ("REFUTED", "empirical", None),
    "H.drift_forecast_mechanistic": ("SUPPORTED", "empirical", None),
}


def test_lean_evidence_is_current_and_binds_rules(corpus):
    assert corpus.lean_ok
    statuses = {r.status for r in corpus.rules}
    assert statuses <= {"proved", "informal"}, "a rule cites a Lean theorem that is not currently proved"
    assert all(w.status == "proved" for w in corpus.witnesses)


def test_every_hypothesis_has_a_pinned_verdict(corpus, verdicts):
    assert set(verdicts) == set(EXPECTED) == {h.id for h in corpus.hypotheses}
    for hid, (status, strength, pruning) in EXPECTED.items():
        v = verdicts[hid]
        assert (v.status, v.strength, v.pruning) == (status, strength, pruning), hid
        json.dumps(v.to_dict(corpus), ensure_ascii=False)


def _route(v, leaf):
    return next(r for r in v.revival if r.get("negate") == leaf or r.get("assume") == leaf)


def test_dead_hypotheses_cite_lean_and_revival_routes(corpus, verdicts):
    fill = verdicts["H.msp_dimension_fill"]
    assert fill.proof.rules_used() == ["R.Tdim_lip"] and corpus.rule("R.Tdim_lip").lean
    # Only a non-Lipschitz (pathological) writer escapes, and only as a possibility exhibited by a witness.
    assert _route(fill, "writer.locally_lipschitz") == {
        "negate": "writer.locally_lipschitz", "leaf_kind": "design", "status": "certified_witness", "witness": "W.dimH_regularity"}
    assert _route(verdicts["H.msp_more_states"], "writer.donor_only")["witness"] == "W.recipient_state"
    assert _route(verdicts["H.additive_context"], "displacement.additive")["witness"] == "W.interaction"
    # Drift: only zero bias revives a power law, and then only the degenerate exponent 0 (informal steps).
    drift = _route(verdicts["H.drift_power_law"], "bias.nonzero")
    assert drift["status"] == "argued" and drift["proof"]["ref"] == "R.const_power"
    scale = _route(verdicts["H.scale_rule_from_few_sizes"], "prior.class_too_rich")
    assert scale["status"] == "requires"
    few = verdicts["H.few_probes_identify"]
    assert few.witness == "W.calibration_nonid" and all(r["via"] == "change_assumption" for r in few.revival)
    # Panel 1 (K12-a): T7a kills only context-blind recipients; dropping that premise is lifted by a Lean witness.
    blind = verdicts["H.context_blind_donor_pairs"]
    assert blind.proof.rules_used() == ["R.T7a"]
    assert _route(blind, "recipient.context_blind")["witness"] == "W.donor_write_context_readout"
    assert verdicts["H.context_free_donor_pairs"].witness == "W.donor_write_context_readout"
    assert verdicts["H.better_two_point_extrapolator"].proof.rules_used() == ["R.T3b_exact"]


def test_measured_verdicts_are_scoped(verdicts):
    plato = verdicts["H.rotation_plato_key"].per_scope
    assert [plato[f"deep~shallow@{w}"]["result"] for w in (48, 96, 144, 256, 1024)] == [
        "argued_refuted", "argued_refuted", "argued_refuted", "argued_supported", "argued_supported"]
    seeds = verdicts["H.seed_convergence"].per_scope
    assert {k: e["result"] for k, e in seeds.items()} == {"deep": "refuted", "shallow": "open", "gated": "supported"}
    sealed = verdicts["H.drift_forecast_mechanistic"]
    assert {k: e["result"] for k, e in sealed.per_scope.items()} == {"-": "supported"}
    assert "sealed_forecast_within_tolerance" in sealed.per_scope["-"]["measured"]
    assert all(m["scope"] == "toy:drift-001" for m in sealed.measurements)
    assert any("27dde871b9e1" in m.get("detail", "") for m in sealed.measurements)


def test_sealed_forecast_was_decidable_before_its_run(corpus, measurements):
    # Without the T4 run the hypothesis must be open to a single named kill, and suggest must rank that measurement.
    before = [m for m in measurements if m["literal"] != "sealed_forecast_within_tolerance"]
    v = L.evaluate(corpus, corpus.hypothesis("H.drift_forecast_mechanistic"), before)
    assert v.status == "KILLABLE_BY" and ["¬sealed_forecast_within_tolerance"] in v.killable_by
    others = [L.evaluate(corpus, h, before) for h in corpus.hypotheses if h.id != v.hypothesis]
    assert any(r["measure"] == "sealed_forecast_within_tolerance" for r in L.suggest(corpus, [v, *others]))


def test_measurements_from_another_dataset_are_ignored(corpus, measurements):
    foreign = [{**m, "scope": "toy:other"} for m in measurements]
    v = L.evaluate(corpus, corpus.hypothesis("H.cross_family_convergence"), foreign)
    assert v.status in ("KILLABLE_BY", "OPEN") and not v.measurements


def test_random_guess_is_decided_only_by_named_conditions(verdicts):
    v = verdicts["H.no_rule_random_guess"]
    # Only measuring the claim's negation decides it formally; the probe route ends in the informal R.T6c step.
    assert v.killable_by == [["prediction_better_than_random"]]
    argued = {tuple(k) for k in v.argued_killable_by}
    # T6 identifies the map only from noiseless probes; with noise the error is the pseudo-inverse image (T6n).
    assert ("probes.full_rank", "probes.noiseless", "query.within_probed_region", "recipient.linear_on_probed_region") in argued
    assert ("probes.full_rank", "query.within_probed_region", "recipient.linear_on_probed_region") not in argued
    assert all("query.beyond_probed_region" not in k for k in argued | {tuple(k) for k in v.killable_by})


def _adhoc(assumes, claim, form="existential"):
    return C.Hypothesis("adhoc", form, "ad hoc", tuple(map(C.lit, assumes)), C.lit(claim), "test")


def test_only_machine_checked_conflicts_make_a_hypothesis_inconsistent(corpus):
    # R.T6b is Lean-proved: fewer probes than dimensions and full rank contradict.
    formal = L.evaluate(corpus, _adhoc(["probes.fewer_than_dims", "probes.full_rank"], "map_identified_by_probes"))
    assert formal.status == "INCONSISTENT" and formal.conflicts == ["probes.full_rank"]
    # R.relu (network => locally Lipschitz) is informal: its contradiction is reported, not used to discard the premises.
    informal = L.evaluate(corpus, _adhoc(["writer.relu_network", "¬writer.locally_lipschitz"], "written_states_dense"))
    assert informal.status != "INCONSISTENT" and informal.informal_conflicts == ["writer.locally_lipschitz"]
    assert "does not affect machine-checked statuses" in informal.reason


def test_padded_chart_reduction_never_prunes(corpus):
    # R.T1_pad cites a Lean theorem but the padding reduction is informal, so it can argue but never kill (K2-width).
    padded = ["anchors.matched", "chart.padded"]
    clash = L.evaluate(corpus, _adhoc([*padded, "gram_gap_positive", "exact_rotation_exists"], "exact_linear_map_exists"))
    assert clash.status != "INCONSISTENT" and "exact_rotation_exists" in clash.informal_conflicts
    open_ = L.evaluate(corpus, _adhoc(padded, "exact_rotation_exists"))
    assert ["gram_gap_positive"] not in open_.killable_by and ["gram_gap_positive"] in open_.argued_killable_by
    equal = L.evaluate(corpus, _adhoc(["anchors.matched", "chart.equal_dim"], "exact_rotation_exists"))
    assert ["gram_gap_positive"] in equal.killable_by


def test_panel2_gloss_corrections_hold(corpus, verdicts):
    # An empty-interior image can still be dense, so without a compact domain only a measurement decides density.
    assert verdicts["H.msp_dimension_fill_dense_unbounded"].killable_by == [["¬written_states_dense"]]
    assert verdicts["H.msp_dimension_fill_dense_compact"].proof.rules_used() == ["R.Tdim_lip_compact"]
    # In-sample fit is killed by a Lean theorem; held-out accuracy is not.
    assert verdicts["H.probe_fit_semantics"].proof.rules_used() == ["R.T5lin"]
    assert verdicts["H.probe_accuracy_semantics"].killable_by == [["¬probe_accuracy_discriminates_semantics"]]
    # The Gram witness: the gap is positive yet an exact linear (non-orthogonal) map exists and no rotation does.
    holds = set(map(str, corpus.witness("W.gram_needs_orth").holds))
    assert {"gram_gap_positive", "exact_linear_map_exists", "¬exact_rotation_exists"} <= holds
    assert "¬gram_gap_positive" not in holds


def test_informal_steps_argue_but_never_prune(corpus, verdicts):
    for v in verdicts.values():
        if v.status == "ARGUED":
            assert v.pruning is None and v.argues and v.strength == "informal", v.hypothesis
        if v.status == "DEAD" and v.proof is not None:
            assert all(corpus.rule(r).status == "proved" for r in v.proof.rules_used()), v.hypothesis
    assert verdicts["H.rotation_plato_key"].argues == "¬cross_rotation_within_seed_noise"


def test_stale_or_missing_lean_evidence_demotes_kills():
    document, raw = C.read_corpus_json()
    evidence = C.load_lean_evidence()
    root = C.default_lean_root()
    stale = copy.deepcopy(evidence)
    target = next(f for f, info in stale["sources"].items() if any("intrinsic_dim" in t.lower() or "dimH" in t for t in info["theorems"]))
    stale["sources"][target]["sha256"] = "0" * 64
    demoted = C.build(document, raw, stale, lean_root=root)
    assert demoted.rule("R.Tdim_lip").status == "unproved"
    assert L.evaluate(demoted, demoted.hypothesis("H.msp_dimension_fill")).status != "DEAD"

    unvalidated = copy.deepcopy(evidence)
    unvalidated["fixtures_all_rejected"] = False
    none_proved = C.build(document, raw, unvalidated, lean_root=root)
    assert not none_proved.lean_ok and all(r.status in ("unproved", "informal") for r in none_proved.rules)
    still = {h.id: L.evaluate(none_proved, h).status for h in none_proved.hypotheses}
    assert still["H.msp_dimension_gain"] != "DEAD"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["rules"][0]["premises"].append("no_such_atom"), "unknown atom"),
        (lambda d: d["rules"][0].update(premises=[d["rules"][0]["premises"][0] + "@deep"]), "must be unscoped"),
        (lambda d: d["rules"][0].update(lean=["not_a_theorem"]), "absent from the evidence"),
        (lambda d: d["rules"][0].update(lean=[], informal=None), "must say why"),
        (lambda d: d["witnesses"][0].update(holds=["bias.nonzero", "¬bias.nonzero"]), "literal and its negation"),
        (lambda d: d["hypotheses"][0].update(data_scope="toy:x"), "data_scope"),
        (lambda d: d["hypotheses"][0].update(claim=d["hypotheses"][0]["claim"] + "@*"), "scopes list"),
        (lambda d: d["hypotheses"][0].update(assumes=[*d["hypotheses"][0]["assumes"], d["hypotheses"][0]["claim"]]),
         "assumes contain the claim"),
    ],
)
def test_corpus_validation_rejects(mutate, message):
    document, raw = C.read_corpus_json()
    document = copy.deepcopy(document)
    mutate(document)
    with pytest.raises(C.CorpusError, match=message):
        C.build(document, raw, C.load_lean_evidence(), lean_root=C.default_lean_root())


def test_preflight_rejects_a_dense_writer_before_training(corpus):
    design = ["writer.donor_only", "writer.locally_lipschitz", "dim.donor_lt_recipient"]
    report = L.preflight(corpus, design, ["written_states_fill_open_set", "written_states_dense"])
    goal = report["goals"]["written_states_fill_open_set"]
    assert goal["status"] == "DEAD" and goal["rules_used"] == ["R.Tdim_lip"] and not report["conflicts"]
    # Panel 2: an image with empty interior can still be dense (Q in R), so density needs the compact-domain lemma.
    assert report["goals"]["written_states_dense"]["status"] != "DEAD"
    compact = L.preflight(corpus, [*design, "donor.compact_domain"], ["written_states_dense"])["goals"]["written_states_dense"]
    assert compact["status"] == "DEAD" and compact["rules_used"] == ["R.Tdim_lip_compact"]
    with pytest.raises(C.CorpusError, match="unknown atom"):
        L.preflight(corpus, ["writer.typo"], [])


def test_suggest_ranks_only_empirical_deciders(corpus, verdicts):
    ranked = L.suggest(corpus, verdicts.values())
    assert ranked and all(corpus.kind(C.lit(r["measure"])) == "empirical" for r in ranked)
    assert all(r["measure"] != "sealed_forecast_within_tolerance" for r in ranked), "decided by the sealed T4 run"


def _instance(assumes, claim, scopes=()):
    return C.Hypothesis("adhoc", "instance", "ad hoc", tuple(map(C.lit, assumes)), C.lit(claim), "test",
                        data_scope="toy:drift-001", scopes=scopes)


def test_instance_hypotheses_keep_informal_kills_per_scope(corpus):
    v = L.evaluate(corpus, _instance(["anchors.matched", "chart.padded"], "exact_rotation_exists", ("a",)), [])
    assert v.per_scope["a"]["argued_killable_by"] == [["gram_gap_positive"]]
    assert v.argued_killable_by == [["gram_gap_positive"]] and ["gram_gap_positive"] not in v.killable_by
    # one undecided scope: supporting it supports the hypothesis
    assert v.supportable_by == v.per_scope["a"]["supportable_by"]


def test_measured_conflict_is_reported_before_a_kill(corpus):
    dead = ["writer.donor_only", "writer.locally_lipschitz", "dim.donor_lt_recipient", "¬gram_gap_positive"]
    row = {"literal": "gram_gap_positive", "scope": "toy:drift-001", "evidence": "/x", "source": "test"}
    assert L.evaluate(corpus, _instance(dead, "written_states_fill_open_set"), []).status == "DEAD"
    clash = L.evaluate(corpus, _instance(dead, "written_states_fill_open_set"), [row])
    assert clash.status == "INCONSISTENT" and clash.conflicts == ["gram_gap_positive"]


def test_a_universal_lifted_by_a_witness_is_only_possible(corpus, measurements):
    import dataclasses

    fill = dataclasses.replace(corpus.hypothesis("H.msp_dimension_fill"), form="universal")
    route = _route(L.evaluate(corpus, fill, measurements), "writer.locally_lipschitz")
    assert route["status"] == "possible_witness" and route["witness"] == "W.dimH_regularity"


def test_needs_survives_an_informal_conflict_already_in_the_given_facts(corpus):
    facts = L.close(corpus.usable_rules(), {C.lit("writer.relu_network"): "a", C.lit("¬writer.locally_lipschitz"): "a"})
    assert L.conflicts(facts) == [C.lit("writer.locally_lipschitz")]
    routes = L.needs(corpus, C.lit("map_identified_by_probes"), facts)
    assert frozenset(map(C.lit, ["probes.full_rank", "probes.noiseless", "recipient.linear_on_probed_region"])) in routes


def test_preflight_separates_informal_implications(corpus):
    report = L.preflight(corpus, ["writer.relu_network"], [])
    assert report["implied"] == [] and report["implied_informal"] == ["writer.locally_lipschitz"]


def test_suggest_names_open_scopes_of_decided_hypotheses(corpus, verdicts):
    assert verdicts["H.seed_convergence"].status == "REFUTED"
    ranked = {r["measure"]: r["decides"] for r in L.suggest(corpus, verdicts.values())}
    assert "H.seed_convergence@shallow" in ranked["seed_dispersion.shrinks_with_width"]


def test_informal_rules_never_replace_formal_proofs(corpus):
    facts = L.close(corpus.usable_rules(), {C.lit("writer.donor_only"): "a", C.lit("writer.differentiable"): "a",
                                            C.lit("dim.donor_lt_recipient"): "a"})
    for d in facts.values():
        if d.via == "rule" and corpus.rule(d.ref).status == "proved":
            assert d.strength == L.weakest(p.strength for p in d.premises)


# --- numeric non-vacuity: each Lean statement behind a kill is checked on concrete numbers -----------------------


def _orthogonal(rng, d):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def test_gram_certificate_and_rotation_invariance():
    rng = np.random.default_rng(1)
    for _ in range(50):
        X, Y = rng.standard_normal((12, 5)), rng.standard_normal((12, 5))
        Q = _orthogonal(rng, 5)
        assert np.allclose((X @ Q) @ (X @ Q).T, X @ X.T)
        u, _, vt = np.linalg.svd(X.T @ Y)
        best = np.linalg.norm(X @ (u @ vt) - Y)
        bound = np.linalg.norm(X @ X.T - Y @ Y.T) / (np.linalg.norm(X) + np.linalg.norm(Y))
        assert bound <= best + 1e-12 and bound <= np.linalg.norm(X @ Q - Y) + 1e-12
    X = np.array([[1.0]])
    assert not np.allclose((X * 2) @ (X * 2).T, X @ X.T)  # needs orthogonality


def test_bias_dominance_separation_is_not_a_power_law():
    rng = np.random.default_rng(2)
    b, v = rng.standard_normal(6), rng.standard_normal(6)
    n = np.geomspace(1e-4, 1e6, 300)  # spans the crossover at n ~ |v|/|b|
    sep = np.linalg.norm(v) / np.linalg.norm(n[:, None] * b + v, axis=1)
    slope = np.diff(np.log(sep)) / np.diff(np.log(n))
    assert slope.max() - slope.min() > 0.5  # local exponent drifts from ~0 to ~-1
    assert np.isclose(n[-1] * sep[-1], np.linalg.norm(v) / np.linalg.norm(b), rtol=1e-3)
    flat = np.linalg.norm(v) / np.linalg.norm(0 * n[:, None] * b + v, axis=1)
    assert np.allclose(flat, 1.0)  # zero bias: constant, a power law only with exponent 0


def test_calibration_needs_as_many_probes_as_dimensions():
    rng = np.random.default_rng(3)
    d, k = 6, 3
    M = rng.standard_normal((d, k))
    full = rng.standard_normal((d + 2, d))
    recovered, *_ = np.linalg.lstsq(full, full @ M, rcond=None)
    assert np.allclose(recovered, M)
    few = rng.standard_normal((d - 1, d))
    assert np.linalg.matrix_rank(few.T @ few) < d
    null = np.linalg.svd(few)[2][-1]
    assert np.allclose(few @ (M + np.outer(null, np.ones(k))), few @ M)  # two maps, same probe responses


def test_projection_decoder_cannot_be_lossless():
    rng = np.random.default_rng(4)
    U = np.linalg.qr(rng.standard_normal((5, 2)))[0]
    P = U @ U.T
    h1 = rng.standard_normal(5)
    h2 = h1 + (np.eye(5) - P) @ rng.standard_normal(5)
    assert np.allclose(P @ h1, P @ h2) and not np.allclose(h1, h2)


def test_two_point_extrapolation_minimax_bump():
    a, b, xs, M = 1.0, 2.0, 4.0, 0.3
    bump = lambda x: M / 2 * (x - a) * (x - b)
    assert bump(a) == -bump(a) == 0 and bump(b) == -bump(b) == 0
    floor = M / 2 * abs((xs - a) * (xs - b))
    for guess in np.linspace(-5, 5, 41):  # +bump and -bump give identical data, so any guess errs by >= M/2 on one
        assert max(abs(guess - bump(xs)), abs(guess + bump(xs))) >= floor - 1e-12
    line = 0.0  # the line through the observed zeros attains the floor on both: the minimax value is exact
    assert max(abs(line - bump(xs)), abs(line + bump(xs))) == pytest.approx(floor)
