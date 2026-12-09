"""Record how the third blind panel's disputes and single-model findings were resolved.

Usage: python scripts/panel3_verification.py [evidence/knowledge/panel3-adjudication.json]

Reads the panel-3 adjudication (26 models, blind), maps each disputed disposition to the current
panel-1/panel-2 disposition, and maps every single-model finding ("extra") to exactly one outcome.
Fails if any dispute or extra is unmapped, mapped twice, or cites a rule, witness or hypothesis id
missing from the corpus. Writes evidence/knowledge/panel3-verification.json.

The fourth panel (evidence/knowledge/panel4-adjudication.json) re-reviewed those resolutions and the panel-1/panel-2
dispositions. Its block applies the same checks to its extras, records each entry's confirm/dispute tally without the
models whose canary failed, and requires a recorded answer for every entry five or more counted models disputed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "knowledge"
CORPUS = ROOT / "src" / "cognitive_core" / "knowledge" / "corpus.json"

GRAPH, LOGIC, RETRIEVE, EXPORT, CORPUS_PY = (f"src/cognitive_core/knowledge/{n}" for n in
                                             ("graph_build.py", "logic.py", "retrieve.py", "export.py", "corpus.py"))
TESTS, DOCS = "tests/test_knowledge_graph.py", "docs/knowledge-layer.md"

# cluster -> (outcome, resolution, refs, [model#index, ...])
CLUSTERS = {
    "file-refs-unreachable": (
        "fixed", "Panel 4 (17 of 22) showed the panel-3 fix did not work: File nodes are containers expand() does not "
                 "enter. Now a ref to an evidence file, or to the code deriving literals from it, also targets (by full "
                 "repo path) every hypothesis judged by a measurement that depends on it; an objection reaching no "
                 "hypothesis, rule, witness or theorem is scoped global and listed as an engine-wide threat.",
        [GRAPH, RETRIEVE, TESTS],
        ["gemini-4-hydrogen#1", "gemini-4-neon#0", "gpt-6-astra#0"]),
    "forecast-bounded-label": (
        "fixed", "Estimated-M forecasts are labelled conditional_bound with certified: false and say NOT CERTIFIED; "
                 "a zero second difference yields envelope zero_curvature instead of a zero-width bar. The T3b "
                 "edges stay because the theorems hold given M; the edge premise says M is estimated. Panel 4 (13 of 21) found "
                 "raw Forecast nodes and registry records still said bounded: true; they now say bounded: false.",
        [GRAPH, RETRIEVE, "src/cognitive_core/knowledge/geometry.py", "R.T3b_upper"],
        ["claude-sonnet-5.5#2", "gemini-4-hydrogen#2", "gemini-4-neon#4", "grok-4.6#1"]),
    "missing-estimate-not-unbounded": (
        "fixed", "A forecast with no curvature envelope links R.T3b_upper and R.T3b_none with premise 'none "
                 "established'; retrieval says no error bar was established, and that none exists only if the "
                 "admissible curves have unbounded curvature.", [GRAPH, RETRIEVE, TESTS, "R.T3b_none"],
        ["gpt-6-sol#1", "gpt-6.2-astra#0", "gpt-6.2-sol#1"]),
    "curvature-interval-vs-global": (
        "rescoped", "prior.curvature_bound is glossed as the whole-line class Lean's CurvBounded uses; reducing it "
                    "to the interval through the target is stated as an informal step.", ["R.T3b_upper"],
        ["claude-opus-5.5#1", "gpt-6-luna#1", "gpt-6.2-astra#2"]),
    "rank-increased-affine": (
        "fixed", "The rank_increased gloss covers the writer's output w(X) for linear (X W), affine (X W + C) and "
                 "nonlinear writers, matching W.affine_rank and W.nonlinear_rank (panel 4 found the nonlinear case "
                 "missing); R.T1r bounds only the homogeneous X W.",
        ["W.affine_rank", "W.nonlinear_rank", "R.T1r"], ["gpt-6-sol#0", "gemini-4-hydrogen#3"]),
    "injon-premises": (
        "fixed", "R.T3, R.T3e and R.T3n take sizes.distinct (Set.InjOn) and, where the theorem needs it, "
                 "target.distinct_from_observed as premises.", ["R.T3", "R.T3e", "R.T3n"],
        ["gpt-6-luna#0", "grok-4.6#3", "grok-4.7#0", "grok-4.7#1"]),
    "donor-dimension-gloss": (
        "rescoped", "dim.donor_lt_recipient is glossed as a domain R^k with k < N, not as parameter counts; "
                    "manifold charts are an informal step.", ["R.Tdim_diff", "R.Tdim_lip"],
        ["claude-opus-5.5#3", "gemini-4-argon#0"]),
    "self-asserted-seal": (
        "partial", "A sealed atom, a seal file or a scoring block now forces the check (panel 4 found it opt-in): "
                   "the seal and results files must match the recorded LF-normalised SHA-256 digests, agree on P1 and "
                   "P2, the literal must equal P1 and P2, and the row must carry the seal's scope and point at /scoring "
                   "(tested by tampering). P1 and P2 are compared, not recomputed; the seal's timing is self-attested.",
        [CORPUS_PY, TESTS, DOCS],
        ["claude-sonnet-5.5#3", "gpt-6.2-sol#2"]),
    "author-written-holds": (
        "partial", "W.dimH_regularity now proves ¬donor.compact_domain as a Lean conjunct. W.nonlinear_rank now also "
                   "cites moment_curve_differentiable and maps each holds literal to its conjunct. The remaining "
                   "literals hold by the witness map's form or type (W.affine_rank, W.recipient_state); no check "
                   "derives holds lists from Lean statements, so the gloss stays the weakest link.",
        ["W.dimH_regularity", "W.nonlinear_rank", "W.affine_rank", "W.recipient_state", DOCS],
        ["claude-opus-5.5#2", "gemini-4-argon#4", "gpt-6.2-sol#0", "grok-4.6#0"]),
    "span-vs-intrinsic-encoding": (
        "fixed", "H.span_vs_intrinsic_toy's text now matches its claim literal and no longer equates TwoNN with "
                 "occupied dimension.", ["H.span_vs_intrinsic_toy"], ["gpt-6.2-astra#1", "grok-4.6#2"]),
    "msp-dense-unbounded": (
        "acknowledged", "KILLABLE_BY lists only the claim's negation because no rule decides it; its possibility is "
                        "argued informally with no Lean witness. The text now says the domain is noncompact, not "
                        "unbounded.", ["H.msp_dimension_fill_dense_unbounded"],
        ["claude-opus-5.5#0", "gpt-6-luna#2"]),
    "packet-glossary-omission": (
        "acknowledged", "The panel packet's glossary omitted cross_gram_bound_exceeds_seed_floor; the atom is in "
                        "corpus.json. A packet defect, not a corpus defect.", ["R.T1_floor"],
        ["claude-sonnet-5.5#0"]),
    "rotation-plato-key-argued": (
        "addressed", "H.rotation_plato_key is ARGUED and reported as such; R.T1_float_within is informal and cannot "
                     "prune.", ["H.rotation_plato_key", "R.T1_float_within"], ["claude-sonnet-5.5#1"]),
    "unreachable-rules": (
        "acknowledged", "Rules no current verdict cites serve `check`, preflight and forecasts (T3b); R.T1_floor "
                        "decides nothing on drift-001.", ["R.T1_floor"], ["gemini-4-argon#1"]),
    "float-noise-refutation": (
        "acknowledged", "Every one of the 435 Gram-certificate lower bounds is positive (minimum 0.016948). The gap "
                        "witness is exact rational arithmetic on the stored float values, so it is exact for those "
                        "values, not for unrounded activations; the float margin used elsewhere is heuristic.",
        ["H.exact_rotation", "R.T1_exact"], ["gemini-4-argon#2"]),
    "refuted-hides-other-scopes": (
        "fixed", "A REFUTED reason lists the other scopes' results; since panel 4 (7 of 22: routes were still "
                 "hidden), registry per_scope records export each scope's killable_by, supportable_by and "
                 "argued_killable_by, and suggest() ranks an open or argued scope's routes as H@scope.",
        [LOGIC, "H.seed_convergence"], ["gemini-4-argon#3"]),
    "rules-none-in-deciders": (
        "fixed", "The finding was right when raised (panel 4): _deciders then defaulted to the usable rules. Every "
                 "pruning call and KILLABLE_BY now passes the formal rules; only argued_killable_by uses the usable "
                 "(formal + informal) set, by design.", [LOGIC], ["gemini-4-hydrogen#0"]),
    "argues-first-scope": (
        "partial", "The registry now exports argues, argued_killable_by and open_threats; argues still shows the "
                   "first argued scope when scopes conflict, while the reason lists both. Since panel 4, forecast records also "
                   "carry open_threats inherited through their error-band rules.", [LOGIC, EXPORT, RETRIEVE],
        ["gemini-4-hydrogen#4"]),
    "rescoped-not-open": (
        "acknowledged", "Rescoped objections are treated as resolved by narrowing the claim; they are not listed as "
                        "open threats.", [GRAPH], ["gemini-4-neon#1"]),
    "bias-dominance-doc": (
        "fixed", "BiasDominance.lean's docstring says b = 0 gives no bias logit change and that a balanced batch "
                 "does not imply b = 0.", ["formal_lean/CognitiveCoreProofs/BiasDominance.lean"], ["gemini-4-neon#2"]),
    "k5-vacuity": (
        "partial", "The K5 disposition already states the continuum bound is vacuous; dimension binds instead "
                   "(R.Tdim_lip).", ["R.Tdim_lip"], ["gemini-4-neon#3"]),
    "measurement-key-scope": (
        "fixed", "Measurement citations are keyed by source, scope and literal, so two datasets cannot collide "
                 "(latent: no collision existed).", [GRAPH], ["gpt-6.1-sol#0"]),
    "rule-level-threats": (
        "fixed", "Hypothesis retrieval and the registry include open threats on the rules and witnesses its "
                 "verdict cites, tagged '(via R.X)'.", [RETRIEVE, EXPORT, TESTS], ["gpt-6.1-sol#1"]),
    "countermodel-on-universals": (
        "rebutted", "A countermodel satisfying the premises and the claim's negation refutes a universal claim; "
                    "the DEAD reason names that witness, and revival lists the extra assumptions it violates.", [LOGIC],
        ["grok-4.6#4"]),
}

BENCH_RESOLUTION = ("The benchmark records a fragility caveat: after panel 3, with no change to the scoring code, "
                    "hypothesis-only recall@1 moved from 0.8 to 0.933 while objection prose and other indexed corpus "
                    "text both changed, so the cause is not isolated; no pre-addition ranking artifact exists, so the "
                    "panel-2 drop cannot be reconstructed. Panel 4 majority-disputed the earlier wording 'IDF is "
                    "computed over every node': IDF covers the searchable kinds only. The caveats now say so.")

POST_PANEL3 = [
    "File nodes for file-only objection refs",
    "column-centred Gram witnesses (3x2, 2x1) whose Lean statements carry both halves of the claim; other witnesses' "
    "holds are only partly Lean conjuncts (see author-written-holds)",
    "W.dimH_regularity proves ¬donor.compact_domain",
    "engine contract: informal rules cannot prune or produce INCONSISTENT",
    "forecasts: conditional_bound, certified false, zero_curvature envelope, 'none established' premise",
    "REFUTED reasons list other scopes; measurement keys include scope",
    "open threats inherited via cited rules/witnesses; registry argues/argued_killable_by/open_threats",
    "sealed-result digest check in load_measurements",
    "W.nonlinear_rank cites moment_curve_differentiable",
    "panel-1/panel-2 disposition text revisions; retrieval benchmark fixed point and caveat",
]


PANEL4_FILE = EVIDENCE / "panel4-adjudication.json"
GEOMETRY = "src/cognitive_core/knowledge/geometry.py"
P4_DISPUTE_FLOOR = 5

P4_CLUSTERS = {
    "file-refs-unreachable": (
        "fixed", "See the panel-3 cluster of the same name: evidence-file refs reach dependent hypotheses by full "
                 "path; other file-only objections are engine-wide threats.", [GRAPH, RETRIEVE, TESTS],
        ["claude-opus-5.5#0", "claude-sonnet-5.5#0", "gemini-3.8-flash#1", "gemini-4-argon#0", "gpt-5.3-codex#0",
         "mai-code-2-flash#1"]),
    "basename-keying": (
        "fixed", "File refs are matched to measurement provenance by full repo path, not basename.", [GRAPH],
        ["mai-code-1.1-flash#2"]),
    "idf-wording": (
        "fixed", "The benchmark caveats and docs say IDF is computed over the searchable kinds only.",
        [RETRIEVE, DOCS, "evidence/knowledge/retrieval-benchmark.json"],
        ["claude-sonnet-5.5#1", "gpt-5.3-codex#1", "mai-code-2-flash#0"]),
    "bounded-attribute": (
        "fixed", "Raw Forecast nodes and registry records carry bounded: false next to conditional_bound and "
                 "certified: false.", [GRAPH, EXPORT, TESTS], ["claude-sonnet-5.5#2", "mai-code-2-flash#2"]),
    "seal-opt-in": (
        "partial", "A sealed atom, a seal file or a scoring block forces the check, which now also requires the "
                   "literal to equal P1 and P2, the seal's scope and evidence /scoring. P1 and P2 are compared, not "
                   "recomputed from the raw run.", [CORPUS_PY, TESTS],
        ["claude-haiku-5.5#0", "claude-opus-5.5#1", "gpt-6-sol#0", "grok-4.7#1"]),
    "seal-provenance": (
        "acknowledged", "Seal, results and measurement files come from the same pipeline; digests detect later edits, "
                        "not authorship or timing.", [CORPUS_PY], ["mai-code-1.1-flash#0"]),
    "collinear-curvature": (
        "fixed", "A curvature estimate at or below the float-rounding tolerance of collinear points yields the "
                 "zero_curvature envelope, not a zero-width bar.", [GEOMETRY, TESTS], ["claude-haiku-5.5#1"]),
    "ties": (
        "acknowledged", "Differences within the float margin, including exact ties, decide neither literal; the "
                        "gate is conservative by design.", [GEOMETRY], ["gemini-3.8-flash#0"]),
    "argued-chaining": (
        "rebutted", "argued_killable_by uses needs(), which chains backward through rules to depth 3 from a closure "
                    "under the usable rules; it is not a single forward step. Chains deeper than 3 are not searched.",
        [LOGIC], ["gemini-3.8-flash#2"]),
    "preflight-informal": (
        "fixed", "preflight reports literals that need an informal rule separately as implied_informal; implied "
                 "holds only formally derived ones.", [LOGIC, TESTS],
        ["gemini-4-argon#1", "gemini-4-neon#0", "gpt-5.6-sol#0"]),
    "T1_floor-nonzero": (
        "addressed", "gram_certificate's hypothesis ||X|| + ||Y|| > 0 follows from R.T1_floor's premise: the measured "
                     "bound is set to 0 when ||X|| + ||Y|| = 0, so a bound clearly above a nonnegative seed floor "
                     "implies it. R.T1_floor's statement says so; it is not a separate premise.",
        ["R.T1_floor", "src/cognitive_core/knowledge/manifold.py"], ["gemini-4-argon#2"]),
    "universal-witness-revival": (
        "fixed", "A witness for a universal's revival route now gives possible_witness, not certified_witness, and a "
                 "witness route whose strengthened assumptions a second witness still satisfies is still_dead_witness.",
        [LOGIC, TESTS], ["gemini-4-carbon#0"]),
    "moment-curve-holds": (
        "fixed", "W.moment_curve now cites moment_curve_span_exceeds_dimH, whose statement carries both span = 2 and "
                 "dimH <= 1.", ["W.moment_curve", "formal_lean/CognitiveCoreProofs/IntrinsicDim.lean"],
        ["gemini-4-carbon#1"]),
    "instance-argued-killable": (
        "fixed", "_evaluate_instance fills argued_killable_by per open or argued scope from the usable rules, minus "
                 "the formal routes.", [LOGIC, TESTS],
        ["gemini-4-carbon#2", "gemini-4-hydrogen#0", "gemini-4-neon#1", "gpt-5.6-sol-fast#0"]),
    "cross-gram-mixed-widths": (
        "acknowledged", "The global literal needs every cross-family certificate, unequal widths included, clearly "
                        "above the larger floor of its two cells; that implies the same for every equal-width cell. "
                        "Per-cell certified literals are not emitted, so the gate is conservative, not wrong, and "
                        "R.T1_floor still needs chart.equal_dim separately.", [GEOMETRY], ["gemini-4-hydrogen#1", "gemini-4-neon#2"]),
    "needs-base-conflict": (
        "fixed", "needs() rejects a route only if it adds a conflict beyond those the given facts already have, so "
                 "an informal base conflict no longer hides every route.", [LOGIC, TESTS], ["gemini-4-hydrogen#2"]),
    "scoped-deciders": (
        "fixed", "Per-scope Decides edges keep their scope, so a condition deciding one scope is not advertised as "
                 "deciding the whole hypothesis.", [GRAPH, TESTS], ["gpt-6-astra#0", "gpt-6.1-sol#0"]),
    "judges-overcite": (
        "fixed", "An instance verdict cites only the measurement rows that are leaves of a per-scope proof.",
        [LOGIC, TESTS], ["gpt-6.1-terra#0", "gpt-6.2-astra#0", "gpt-6.2-sol#0"]),
    "instance-dead-before-conflict": (
        "fixed", "The formal measurement-conflict check runs before the a priori DEAD branch.", [LOGIC, TESTS],
        ["gpt-6.2-astra#1"]),
    "rounding": (
        "fixed", "Bounds are rounded outward: lower bounds toward -inf, upper bounds toward +inf.", [GEOMETRY],
        ["gpt-6.2-astra#2"]),
    "observed-target": (
        "fixed", "A target at or inside the largest observed width gets envelope not_extrapolation, not an "
                 "estimated band.", [GEOMETRY, TESTS], ["gpt-6.2-sol#1"]),
    "range-separation": (
        "acknowledged", "Separating the two global ranges is stricter than the atom's pointwise test, so the literal "
                        "is emitted less often, never wrongly.", [GEOMETRY], ["gpt-6.2-sol#2"]),
    "unbounded-status": (
        "fixed", "not_estimated says no error bar was established; R.T3b_none and prior.curvature_unbounded name the "
                 "class of quadratic bumps T3b none needs.", [GEOMETRY, RETRIEVE, "R.T3b_none"],
        ["grok-4.7#0", "grok-4.7#2"]),
    "packet-schema-mimicry": (
        "acknowledged", "Not an injection: the lines are claude-haiku-5.5's own panel-3 answers to later claims (C3, "
                        "C7, C8), which the panel-3 parser appended to the preceding dispute reason; the panel-4 packet "
                        "quoted those reasons verbatim. Panel-4 votes are parsed from each model's own answer.",
        ["evidence/knowledge/panel3-adjudication.json", "scripts/panel_adjudicate.py"], ["claude-sonnet-5#0"]),
    "holds-translation": (
        "acknowledged", "holds lists are author-written glosses of Lean statements; no check derives them (the "
                        "panel-3 cluster author-written-holds).", ["W.nonlinear_rank", "W.affine_rank"], ["mai-code-1.1-flash#1"]),
}

# current answer to every panel-4 entry that P4_DISPUTE_FLOOR or more counted models disputed
P4_ANSWERS = {
    "X-file-refs-unreachable": "after panel 4, full-path provenance links reach dependent hypotheses; other file-only "
                               "objections are engine-wide threats",
    "X-forecast-bounded-label": "after panel 4, bounded false on raw Forecast nodes and registry records",
    "X-missing-estimate-not-unbounded": "no bar established; T3b none needs every quadratic bump, and unbounded "
                                        "curvature alone is necessary, not sufficient",
    "X-self-asserted-seal": "the check is forced and binds literal, scope and evidence; timing is self-attested and "
                            "P1/P2 are compared, not recomputed",
    "X-refuted-hides-other-scopes": "after panel 4, per-scope routes are exported and suggest() ranks open scopes",
    "X-engine-informal": "after panel 4, preflight reports implied_informal separately",
    "D-BENCH": "IDF is over searchable kinds; the cause of later recall moves is not isolated",
    "D-P2-K2-eps": "0 of 288 is an instance fact on drift-001, the margin is heuristic, and R.T1_floor's nonzero "
                   "premise follows from its bound",
    "D-P2-K9-batch-var": "after panel 4, the results-file ref reaches H.drift_forecast_mechanistic by full path",
    "D-P2-T1r-increment": "the gloss covers linear, affine and nonlinear w(X); R.T1r bounds only homogeneous X W",
    "D-P2-dispositions-general": "panel 4 reviewed the revisions; the K3-increment and K4-span corrections made after "
                                 "it are unreviewed",
    "D-P2-forecast-uncertified": "after panel 4, bounded false on raw Forecast nodes and registry records",
    "D-P2-msp-fill-readings": "the fourth reading is a noncompact domain (unbounded, or bounded but not closed)",
    "D-P2-random-guess-informal": "R.T3x is informal support that yields ARGUED, not a kill route; no chance "
                                  "baseline is defined",
    "D-P2-retrieval-adequacy": "IDF is over searchable kinds; all-kinds recall stays below 1.0 at k = 3 and 6",
}

# panel-4 entries that reviewed a post-panel-3 revision rather than a panel-3 cluster
P4_REVISIONS = {"X-gram-centring": "rescoped", "X-engine-informal": "fixed"}

POST_PANEL4 = [
    "file-only objections: full-path provenance links, otherwise engine-wide",
    "forecast bounded: false on raw nodes and registry; forecast records list open objections on their band rules",
    "rank_increased gloss covers nonlinear writers; K3-increment and K4-span dispositions narrowed",
    "sealed-result check forced by sealed atom or seal file; literal, scope and /scoring bound",
    "preflight implied_informal; per-scope argued_killable_by; scoped Decides; leaf-only Judges citations",
    "zero_curvature on rounding-level curvature; not_extrapolation for observed targets; outward rounding",
    "Lean: moment_curve_span_exceeds_dimH, affine_write_can_raise_rank_not_linear, "
    "interaction_displacement_not_additive, recipient_state_adds_writes_not_donor_only",
    "T3b none wording: unbounded curvature is necessary, not sufficient",
    "LeanAudit graph node omits the audit wall-clock seconds, so re-running an unchanged Lean audit keeps the graph digest",
    "Lean source and corpus.json hashes fold CRLF to LF, so a fresh checkout under any core.autocrlf setting keeps "
    "the proofs current and the graph digest unchanged (the audit record had hashed a worktree whose files mixed "
    "CRLF and LF, which no clone reproduces); Lean audit re-run to record the normalised hashes",
    "panel adjudicator moved into the repo (scripts/panel_adjudicate.py) with its inputs; it now parses "
    "' || '-joined answers, which raised claude-haiku-5.5 and claude-opus-5.5 from 8 and 13 counted panel-4 entries "
    "to 57 and corrected one claude-opus-5.5 vote, and reads every id a finding's header names, which added "
    "gemini-4-carbon's panel-3 dispute of P2-dimH-witness",
]


def panel4(adj: dict, ids: set[str], current: dict, panel3_outcomes: dict) -> dict:
    failed = {m: sorted(s for s, ok in t.items() if not ok) for m, t in adj["token_ok"].items()}
    failed = {m: f for m, f in failed.items() if f}
    expected = {f"{m}#{i}": text for m, xs in adj["extras"].items() for i, text in enumerate(xs)}
    seen: dict[str, str] = {}
    extras = []
    for cluster, (outcome, resolution, refs, members) in P4_CLUSTERS.items():
        _check_refs(cluster, refs, ids)
        for member in members:
            if member not in expected:
                raise SystemExit(f"panel4 {cluster}: no such extra {member}")
            if member in seen:
                raise SystemExit(f"panel4 {member} mapped to both {seen[member]} and {cluster}")
            seen[member] = cluster
        counted = sorted({m.split("#")[0] for m in members} - set(failed))
        extras.append({"cluster": cluster, "agreement": "AGREED" if len(counted) >= 2 else "SINGLE",
                       "models": members, "counted_models": counted, "outcome": outcome, "resolution": resolution,
                       "refs": refs, "findings": {m: expected[m] for m in members}})
    if missing := sorted(set(expected) - set(seen)):
        raise SystemExit(f"panel4 unmapped extras: {missing}")

    tallies, answers = [], {}
    for eid, agg in adj["aggregate"].items():
        votes = {v: [m for m in agg.get(v, []) if agg["section"] not in failed.get(m, ())]
                 for v in ("CONFIRM", "DISPUTE", "CANNOT_VERIFY")}
        if eid == "D-BENCH":
            now = {"file": "retrieval-benchmark.json", "bucket": "caveat"}
        elif eid.startswith("D-"):
            if eid[2:] not in current:
                raise SystemExit(f"panel4 {eid} has no current disposition")
            now = current[eid[2:]]
        elif eid[2:] in panel3_outcomes:
            now = {"file": "panel3-verification.json", "bucket": panel3_outcomes[eid[2:]]}
        else:
            now = {"file": "panel3-verification.json", "bucket": P4_REVISIONS[eid]}
        row = {"id": eid, "section": agg["section"], **{k.lower(): len(v) for k, v in votes.items()}, "current": now}
        if len(votes["DISPUTE"]) >= P4_DISPUTE_FLOOR:
            if eid not in P4_ANSWERS:
                raise SystemExit(f"panel4 {eid}: {len(votes['DISPUTE'])} disputes but no recorded answer")
            row["answer"] = answers[eid] = f"{now['bucket']}: {P4_ANSWERS[eid]}"
        tallies.append(row)
    if stale := sorted(set(P4_ANSWERS) - set(answers)):
        raise SystemExit(f"panel4 answers for entries below the dispute floor: {stale}")

    counts: dict[str, int] = {}
    for e in extras:
        counts[e["outcome"]] = counts.get(e["outcome"], 0) + len(e["models"])
    return {
        "adjudication": {"file": PANEL4_FILE.name, "sha256": text_sha(PANEL4_FILE), "models": len(adj["statuses"]),
                         "entries": len(adj["entries"]), "script": "scripts/panel_adjudicate.py",
                         "inputs": {n: text_sha(EVIDENCE / n) for n in
                                    ("panel4-review.json", "panel4-packet.txt", "panel4-tokens.json")}},
        "excluded_votes": failed,
        "exclusion_rule": ("a section's votes are dropped when that section's canary token is missing or wrong; a "
                           "model with any failed section has its extras listed but not counted toward agreement"),
        "coverage": adj["coverage"],
        "uncounted": {m: "answered per claim, not per entry" for m, c in adj["coverage"].items()
                      if c == 0 and len(failed.get(m, [])) < len(adj["token_ok"][m])},
        "tallies": tallies,
        "majority_disputed": [t["id"] for t in tallies if t["dispute"] > t["confirm"]],
        "cannot_verify": adj["cannot_verify"],
        "extras": extras,
        "extra_counts": {"findings": len(expected), "clusters": len(extras),
                         "agreed_clusters": sum(e["agreement"] == "AGREED" for e in extras), "by_outcome": counts},
        "post_panel4_revisions": POST_PANEL4,
        "review_status": "post-panel-4 revisions are unreviewed (no panel 5)",
    }


def _check_refs(cluster: str, refs: list[str], ids: set[str]) -> None:
    for ref in refs:
        if "/" not in ref and ref not in ids:
            raise SystemExit(f"{cluster}: unknown corpus id {ref}")
        if "/" in ref and not (ROOT / ref).exists():
            raise SystemExit(f"{cluster}: missing file {ref}")


def text_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(adjudication: Path) -> int:
    adj = json.loads(adjudication.read_text(encoding="utf-8"))
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    ids = {x["id"] for key in ("rules", "witnesses", "hypotheses") for x in corpus[key]}
    current = {}
    for name in ("panel1-dispositions.json", "panel2-dispositions.json"):
        for entry in json.loads((EVIDENCE / name).read_text(encoding="utf-8"))["entries"]:
            current[entry["id"]] = {"file": name, "bucket": entry["bucket"]}

    disputes = []
    for did, by_model in sorted(adj["disputes"].items()):
        if did == "BENCH":
            now = {"file": "retrieval-benchmark.json", "bucket": "caveat", "resolution": BENCH_RESOLUTION}
        elif did in current:
            now = current[did]
        else:
            raise SystemExit(f"dispute {did} has no current disposition")
        disputes.append({"id": did, "disputed_by": sorted(by_model),
                         "proposed_buckets": sorted({v.get("bucket") or "" for v in by_model.values()} - {""}),
                         "current": now})

    expected = {f"{m}#{i}": text for m, xs in adj["extras"].items() for i, text in enumerate(xs)}
    seen: dict[str, str] = {}
    extras = []
    for cluster, (outcome, resolution, refs, members) in CLUSTERS.items():
        _check_refs(cluster, refs, ids)
        for member in members:
            if member not in expected:
                raise SystemExit(f"{cluster}: no such extra {member}")
            if member in seen:
                raise SystemExit(f"{member} mapped to both {seen[member]} and {cluster}")
            seen[member] = cluster
        extras.append({"cluster": cluster, "agreement": "AGREED" if len({m.split('#')[0] for m in members}) >= 2
                       else "SINGLE", "models": members, "outcome": outcome, "resolution": resolution, "refs": refs,
                       "findings": {m: expected[m] for m in members}})
    missing = sorted(set(expected) - set(seen))
    if missing:
        raise SystemExit(f"unmapped extras: {missing}")

    lean = json.loads((EVIDENCE / "lean-axioms.json").read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for e in extras:
        counts[e["outcome"]] = counts.get(e["outcome"], 0) + len(e["models"])
    out = {
        "schema": "knowledge.panel-verification/1",
        "panel": 3,
        "adjudication": {"file": adjudication.name, "sha256": text_sha(adjudication),
                         "models": len(adj["statuses"]), "entries": len(adj["entries"]),
                         "script": "scripts/panel_adjudicate.py",
                         "inputs": {n: text_sha(EVIDENCE / n) for n in
                                    ("panel3-review.json", "panel3-packet.txt", "panel3-tokens.json")}},
        "disputes": disputes,
        "cannot_verify": adj["cannot_verify"],
        "extras": extras,
        "extra_counts": {"findings": len(expected), "clusters": len(extras),
                         "agreed_clusters": sum(e["agreement"] == "AGREED" for e in extras), "by_outcome": counts},
        "lean_audit": {"audit_sha256": lean["audit_sha256"], "ok": lean["ok"], "toolchain": lean["toolchain"],
                       "mathlib_rev": lean["mathlib_rev"]},
        "post_panel3_revisions": POST_PANEL3,
        "review_status": "panel 4 reviewed the post-panel-3 revisions; see panel4",
    }
    if PANEL4_FILE.is_file():
        out["panel4"] = panel4(json.loads(PANEL4_FILE.read_text(encoding="utf-8")), ids, current,
                               {c: v[0] for c, v in CLUSTERS.items()})
    path = EVIDENCE / "panel3-verification.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(path.relative_to(ROOT)), "disputes": len(disputes), **out["extra_counts"],
                      **({"panel4": {**out["panel4"]["extra_counts"], "majority_disputed": out["panel4"]["majority_disputed"]}}
                         if "panel4" in out else {})}))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else EVIDENCE / "panel3-adjudication.json"))
