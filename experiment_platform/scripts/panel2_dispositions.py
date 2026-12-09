"""Write evidence/knowledge/panel2-dispositions.json: one disposition per cluster of the final blind panel 2.

Usage: python scripts/panel2_dispositions.py evidence/knowledge/panel2-adjudication.json

Unlike panel 1, every cluster is covered, AGREED (two or more models) and SINGLE (one model) alike. Each entry
records its agreement. A SINGLE finding was kept only after an attempt to disprove it; the bucket records the
outcome (``rebutted`` when the disproof succeeded). References resolve exactly as for panel 1.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel1_dispositions import (  # noqa: E402
    BUCKETS, GEOM, GRAPH, LOGIC, RETRIEVE, ROOT, SCHEMA, T4, T4_SEAL, TESTS, agreed_digest, check_refs,
)

OUT = ROOT / "evidence" / "knowledge" / "panel2-dispositions.json"
P1 = "evidence/knowledge/panel1-dispositions.json"
CORPUS = "src/cognitive_core/knowledge/corpus.json"
BENCH = "evidence/knowledge/retrieval-benchmark.json"

D = {
    # C1: rule and witness glosses
    "P2-gram-only": ("fixed", "R.T9 is restated for a statistic of the two self-Grams, F(XX^T, YY^T), with the Lean lemma "
                     "for one-sided rotation of X; cross-Gram statistics such as X Y^T are outside statistic.gram_only "
                     "and can detect rotation.", ["R.T9", "lean:gram_pair_statistic_rotation_invariant"]),
    "P2-gram-witness-polarity": ("fixed", "Panel 3 showed the old 2x2 witness was wrong after centring and trace "
                                 "scaling (I_2 and diag(2, 1) centre to the same Gram). W.gram_needs_orth now cites "
                                 "gram_obstruction_needs_orthogonality_centred: column-centred 3x2 X, Y with X Q = Y for "
                                 "Q = diag(2, 1), Y Y^T != c X X^T for every c, and X R != Y for every orthogonal R. The "
                                 "witness is tiny and exact, not typical data.",
                                 ["W.gram_needs_orth", "lean:gram_obstruction_needs_orthogonality_centred"]),
    "P2-T8-decoder": ("rebutted", "R.T8b and R.T8c have different premises. R.T8b needs decoder.projection (the decoder "
                      "is the orthogonal projection) and cites complement_loss_pos. R.T8c needs decoder.sees_projection_only "
                      "and targets.share_projection (two targets with one projection) and cites "
                      "projection_decoder_not_lossless. The panel-3 counterexample (dec(u) = u + (0, 1), one target) "
                      "satisfies neither premise set, so neither rule fires.",
                      ["R.T8b", "R.T8c", "lean:complement_loss_pos"]),
    "P2-informal-steps": ("fixed", "Informal rules carry an 'informal' field and no conclusion reached through one can "
                          "be formal: such verdicts are ARGUED, never DEAD or SUPPORTED. Panel 3 found informal rules "
                          "still drove INCONSISTENT, KILLABLE_BY and revival routes; the engine now runs conflicts and "
                          "deciders on formal rules only and reports informal ones as informal_conflicts and "
                          "argued_killable_by. Panel 4 found two leaks, both fixed: preflight listed informally "
                          "derived literals in implied (they are now in implied_informal), and scoped instances never "
                          "filled argued_killable_by (they now do, per scope).",
                          ["R.relu", "R.T1_pad", "R.T3x", LOGIC, TESTS]),
    "P2-T7a-donor-only": ("fixed", "R.T7a now requires writer.donor_only, as donor_only_pair_fails does.", ["R.T7a"]),
    "P2-dimH-witness": ("fixed", "W.dimH_regularity cites a surjection R -> R^2 whose Lean statement gives dimH 2, "
                        "range = univ, nonempty interior, not differentiable and not locally Lipschitz, which are "
                        "the literals it holds. After panel 3 the noncompact domain (not IsCompact univ in R) is also "
                        "a Lean conjunct; writer.donor_only holds by the map's type R -> R^2.",
                        ["W.dimH_regularity", "lean:dimH_bound_needs_regularity"]),
    "P2-Tdim-lip-dim": ("fixed", "R.Tdim_lip_dim cites the image lemma dimH (w '' S) <= dimH S.",
                        ["R.Tdim_lip_dim", "lean:writer_image_dimH_le_of_locallyLipschitz"]),
    "P2-T2-cardinality": ("fixed", "R.T2 also cites a cardinal form, #(w '' S) <= #S, for any donor set, finite or not.",
                          ["R.T2", "lean:donor_only_distinct_writes_card"]),
    "P2-T5-probe": ("fixed", "R.T5 and R.T5lin concern in-sample fit only. Held-out accuracy is the separate "
                    "H.probe_accuracy_semantics, which no theorem here decides (KILLABLE_BY).",
                    ["R.T5", "R.T5lin", "H.probe_accuracy_semantics"]),
    "P2-random-guess-informal": ("partial", "R.T3x is informal, so H.no_rule_random_guess_extrapolation is ARGUED, not "
                                 "DEAD or SUPPORTED. R.T3x is the informal support for that verdict (it argues "
                                 "¬prediction_better_than_random); it is not a kill route, so argued_killable_by is "
                                 "empty. Its formal killable_by is the atom prediction_better_than_random, "
                                 "which has no chance baseline: 'no prediction beats chance' would need a measure over "
                                 "laws, and none is defined.",
                                 ["H.no_rule_random_guess_extrapolation", "R.T3x", LOGIC]),
    "P2-span-intrinsic-informal": ("partial", "The REFUTED verdict rests on a measured literal about the TwoNN "
                                   "estimate itself (span rank exceeds the estimate), and the hypothesis text is now its "
                                   "exact negation. R.span_metric, which reads the estimate as intrinsic dimension, is "
                                   "informal and decides no verdict. TwoNN runs on 128 rows in 24 ambient coordinates and "
                                   "has unquantified bias, so the literal says nothing certified about the true intrinsic "
                                   "dimension. The comparison requires every span rank to exceed every estimate (global "
                                   "range separation), which is stricter than a pointwise comparison.",
                                   ["H.span_vs_intrinsic_toy", "R.span_metric", GEOM]),
    "P2-T1r-increment": ("fixed", "rank_increased is defined on the writer's output w(X) before anything is added to "
                         "the recipient's state: X W for a linear writer, X W + C for an affine one, the map itself "
                         "for a nonlinear one such as x -> (x, x^2). R.T1r bounds only the linear case, "
                         "rank (X W) <= rank X; both writer-rank hypotheses now say so. Panel 4 found the gloss still "
                         "omitted nonlinear writers and K3-increment still extended R.T1r to X W + C; both are "
                         "corrected. The bound does not hold for R + X W (R = diag(1, 0), X W = diag(0, 1)).",
                         ["R.T1r", "H.linear_writer_rank", "H.affine_writer_rank", "lean:linear_write_rank_le",
                          "W.affine_rank", "W.nonlinear_rank"]),
    "P2-T4-premises": ("partial", "R.T4 requires gain_nonzero, v.nonzero and no_exact_cancellation and cites the "
                       "nondegenerate lemmas: sep_not_power_law over real widths n > 0 and sep_not_power_law_nat over "
                       "integer widths, so the integer-width reading is covered; R.T4a requires gain_positive and cites the positive-limit lemma. Still "
                       "open: the Lean statements use one fixed inner product, while the empirical norm is a Fisher "
                       "seminorm that varies with width and degenerates where p(1 - p) = 0; that bridge is not proved, "
                       "and the inner-product premise matters (under an L-infinity norm the separation can be an exact "
                       "power law). The empirical instantiation is conditional on it. Rebutted: R.T4n does not need "
                       "gain_nonzero, since b = 0 gives sep(n) = kappa*c, width-constant even when kappa*c = 0.",
                       ["R.T4", "R.T4a", "R.T4n", "lean:sep_not_power_law_nat", "lean:sep_not_power_law",
                        "lean:sep_mul_n_tendsto_pos", "lean:sep_const_of_no_bias"]),
    "P2-dense-vs-interior": ("partial", "R.Tdim_diff and R.Tdim_lip now conclude only that the written states fill no "
                             "open set (empty interior). Non-density needs a compact domain and is a separate rule. "
                             "The compact rules assume differentiability (R.Tdim_diff_compact) or local Lipschitzness "
                             "(R.Tdim_lip_compact) on all of R^k, more than the image of a compact K needs; the premise "
                             "is stronger than necessary, so they apply to fewer writers than they could. The rules "
                             "are stated for donor coordinates in R^k; for a donor manifold the reduction is chart by "
                             "chart (countably many charts, and dimH is countably stable), and that reduction is "
                             "informal. The sup norm on R x R versus the Euclidean norm is harmless: dimH is invariant "
                             "under bi-Lipschitz maps.",
                             ["R.Tdim_diff", "R.Tdim_lip", "R.Tdim_diff_compact", "R.Tdim_lip_compact",
                              "lean:writer_range_interior_empty", "lean:writer_compact_image_not_dense",
                              "lean:writer_compact_image_not_dense_of_locallyLipschitz"]),
    "P2-affine-gloss": ("rebutted", "writer.affine, scale_rule_known, gram_agreement and representations_identical "
                        "all have glossary entries in the corpus atoms.", [CORPUS, "H.affine_writer_rank"]),
    "P2-T3n-class": ("fixed", "R.T3n's premise is now prior.polynomial_degree_lt_sizes, the class low_degree_identifiable "
                     "proves identifiable.", ["R.T3n", "lean:low_degree_identifiable"]),
    "P2-T3b-premises": ("fixed", "R.T3b_none takes the positive premise prior.curvature_unbounded; both T3b rules need "
                        "target.distinct_from_observed, and prior.curvature_bound states M > 0.",
                        ["R.T3b_none", "R.T3b_minimax"]),
    # C2: hypothesis encodings
    "P2-probe-strawman": ("fixed", "Fit and accuracy are split. H.probe_fit_semantics is killed for linear probes too "
                          "(R.T5lin); held-out accuracy against control labellings is H.probe_accuracy_semantics, "
                          "left open.", ["R.T5lin", "H.probe_fit_semantics", "H.probe_accuracy_semantics",
                                          "lean:linear_probe_realises_every_labelling"]),
    "P2-additive-context": ("fixed", "H.additive_context is now only the write-site displacement (killed by R.T7b); "
                            "downstream effects are H.additive_context_downstream, shown POSSIBLE by a witness.",
                            ["H.additive_context", "H.additive_context_downstream", "W.downstream_nonlinear"]),
    "P2-msp-fill-readings": ("fixed", "The readings are split: an open region (DEAD via R.Tdim_lip), density for a "
                             "compact donor domain (DEAD via R.Tdim_lip_compact), density for a noncompact domain "
                             "(unbounded, or bounded but not closed; open, KILLABLE_BY) and ReLU writers (ARGUED via "
                             "informal R.relu). The panel-1 K4-toy "
                             "entry is rescoped to the same readings. A panel-3 objection that the exact-cloud checks "
                             "compare floats is rebutted: they are exact on the stored float values (not on unrounded "
                             "activations), and noise tolerance enters only through the separate float rules.",
                             ["H.msp_dimension_fill", "H.msp_dimension_fill_dense_compact",
                              "H.msp_dimension_fill_dense_unbounded", "H.msp_dimension_fill_relu", "R.Tdim_lip_compact"]),
    "P2-cka-identity": ("partial", "H.cka_identity is the literal 'equal as maps' reading, killed by W.gram_not_identity "
                        "(now centred: X = [1, -1]^T and Y = -X, so Y = X Q with Q = -1, det -1). The 'detects "
                        "rotation' reading is H.cka_detects_rotation, killed by R.T9. Panel 3 noted that detecting a "
                        "rotation is not the same claim as 'equal up to an orthogonal map'; that positive reading is "
                        "H.cka_equal_up_to_orthogonal, ARGUED via the informal R.gram_orth (the SVD argument is not "
                        "formalised), so it is stated but not proved.",
                        ["H.cka_identity", "W.gram_not_identity", "lean:gram_agreement_not_identity_centred",
                         "H.cka_detects_rotation", "R.T9", "H.cka_equal_up_to_orthogonal", "R.gram_orth"]),
    "P2-span-chart-strawman": ("addressed", "H.span_lossless_chart is the all-targets reading (R.T8d); in-span targets "
                               "are written exactly (W.span_exact), so the narrower claim is not killed.",
                               ["H.span_lossless_chart", "R.T8d", "W.span_exact", "lean:chart_write_lossy_of_lt"]),
    "P2-engine-contract": ("fixed", "Existentials with only a witness are POSSIBLE, not SUPPORTED, and informal steps "
                           "yield ARGUED. Since panel 3, informal rules can neither prune a hypothesis nor make one "
                           "INCONSISTENT; test_only_machine_checked_conflicts_make_a_hypothesis_inconsistent and "
                           "test_padded_chart_reduction_never_prunes pin this, and tests pin the eight statuses.",
                           [LOGIC, TESTS]),
    # C3: sealed forecast T4
    "P2-seal-timestamp": ("acknowledged", "Seal provenance is self-attested. Training is deterministic and could "
                          "predate the seal commit; only a CI-triggered run or a public randomness beacon would order it.",
                          [T4_SEAL, "H.drift_forecast_mechanistic"]),
    "P2-comparator": ("partial", "A local-slope comparator was sealed and scored. The mechanistic forecast beats it at "
                      "both held-out widths (log error 0.042 vs 0.414 at 16384, 0.048 vs 0.904 at 65536), but only the "
                      "pooled power law gated the criterion and no competing crossover family was sealed.",
                      [T4, "H.drift_forecast_mechanistic"]),
    "P2-tolerance-band": ("acknowledged", "The x1.5 band is loose next to the seed spread. Observed/forecast ratios "
                          "were 1.043 and 1.049, but a tighter band was not sealed and tightening after the fact is "
                          "not a test.", [T4, T4_SEAL]),
    "P2-zero-width": ("acknowledged", "The zero widths came from 4-decimal rounding in the review packet, which was a "
                      "real display defect. Unrounded, the seeds differ and the 95% t-intervals are "
                      "[5.3838e-4, 5.5017e-4] at 16384 and [1.36924e-4, 1.37741e-4] at 65536. Both mechanistic point "
                      "forecasts fall below these intervals (observed/forecast 1.043 and 1.049), so the forecast is "
                      "biased low by about 4-5% even though it passes the sealed x1.5 band; the power-law forecasts "
                      "are far outside (ratios 0.31 and 0.11).", [T4]),
    "P2-gating-estimator": ("partial", "The gated form was fitted after widths 64-4096 were seen. The premise-derived "
                            "forecast from measured v, b and rho erred less (log error 0.0046 and 0.0072) but was "
                            "secondary. A new seal gating on it is the remedy.", [T4, "H.drift_forecast_mechanistic"]),
    "P2-few-seeds": ("acknowledged", "Three seeds, one task, muP and a single KL-matched treatment step. The result is "
                     "a scoped toy instance (data_scope toy:drift-001).", ["H.drift_forecast_mechanistic", T4]),
    "P2-premise-drift": ("deferred", "Premise constancy is checked only by linear slopes of v and b over six widths; "
                         "second-order drift in log width is untested.", [T4, "R.T4"]),
    # C5: graph and retrieval
    "P2-retrieval-adequacy": ("partial", "BM25 recall on 15 author-written queries is recorded in the benchmark file, "
                              "over all searchable kinds and with kinds=['Hypothesis']. IDF is computed over the "
                              "searchable kinds only (hypotheses, rules, witnesses, literals, measurements, forecasts, "
                              "Lean theorems, families, checkpoints and objections), so objection prose is in the "
                              "index. The numbers are fragile: after panel 3, hypothesis-only recall@1 moved from 0.8 "
                              "to 0.933 and the all-kinds misses changed with no change to the retrieval code, while "
                              "review prose and corpus text both changed, so the cause is not isolated. Over all kinds "
                              "recall stays below 1.0 even at k = 3 and k = 6; only kinds=['Hypothesis'] reaches 1.0 "
                              "there. Neither number is evidence of retrieval quality. Whether the graph improves "
                              "hypothesis formation or MSP pipelines is unmeasured.",
                              [RETRIEVE, BENCH]),
    "P2-forecast-uncertified": ("fixed", "Forecast nodes carry certified: false; R.T3b_upper bounds the error only "
                                "given M, and M is estimated. Since panel 4 the raw graph node and the registry "
                                "record also say bounded: false (they said true before) with conditional_bound: true, "
                                "retrieval labels such a forecast conditional_bound and its text says NOT CERTIFIED; forecasts with no envelope carry the "
                                "envelope value (not_estimated or zero_curvature), link both R.T3b_upper and "
                                "R.T3b_none with premise 'none established' (neither curvature prior is established), "
                                "and retrieval says no error bar was established rather than that none can exist.",
                                [GRAPH, RETRIEVE, TESTS, "R.T3b_upper", "R.T3b_none"]),
    "P2-mds-non-euclidean": ("partial", "The smallest MDS eigenvalue is 7.08e-18 in float64, so none is negative. That "
                             "is numerical consistency with a Euclidean embedding, not a proof that the exact "
                             "distances embed. The 2-D chart keeps only 64.14% of the positive eigenvalue "
                             "mass and distorts badly: deep-256-51 to deep-1024-61 is 0.3317 in the distance matrix but "
                             "0.0148 in the chart. MDS is display only and no verdict reads it.", [GEOM]),
    # C6: panel-1 dispositions
    "P2-dispositions-general": ("fixed", "The panel-1 document was revised twice. After panel 2: K4-C1-vs-Lipschitz, "
                                "K8-chart-premise, K9-precision, K9-batch-var, K15-joint-vacuity, K2-width, K2-eps and "
                                "K8-norm went to partial. After panel 3: K11-noise, K8-constancy, K2-reflection, "
                                "K12-additive, K8-balanced, K9-balanced, K9-dof, K14-chart-rank, K1-float-cert, "
                                "K5-infinite-donors and K9-param-drift went to partial, K3-increment and K4-toy were "
                                "rescoped, and the K2-eps, K2-width, K8-norm, K15-joint-vacuity, K3-affine and K4-span "
                                "texts were corrected. Panel 4 reviewed those revisions and found that K3-increment still "
                                "extended R.T1r to XW + C and K4-span claimed an unproved 'any amount' gap; both texts "
                                "were corrected after panel 4, and those corrections are unreviewed.", [P1]),
    "P2-K9-batch-var": ("fixed", "The panel-1 disposition is now partial; batch-to-batch variance stays unmeasured and "
                        "remains an open threat there. The cited T4 results file is a File node keyed by its full repo "
                        "path. Panel 4 found the earlier basename key never matched the measurement source, so the "
                        "objection reached no hypothesis; it now reaches H.drift_forecast_mechanistic's open threats.",
                        [P1, T4, GRAPH, "H.drift_forecast_mechanistic"]),
    "P2-K11-probe-count": ("fixed", "R.T6z covers centred probes: centring with #probes <= #dims makes A^T A singular.",
                           [P1, "R.T6z", "lean:calibration_needs_enough_probes_centered"]),
    "P2-K15-joint-vacuity": ("partial", "The panel-1 disposition is now partial and says the witness holds lists are "
                             "author-written. After panel 3 the realisable halves of W.address_needs_injective and "
                             "W.linear_probe_dependent_rows, and the noncompact domain of W.dimH_regularity, became "
                             "Lean conjuncts, and W.gram_needs_orth now cites a centred witness. After panel 4, "
                             "W.moment_curve cites moment_curve_span_exceeds_dimH (span and dimH bound in one "
                             "statement). Some holds are still derived rather than stated: W.nonlinear_rank's "
                             "¬writer.linear follows from the rank rise through R.T1r, and its writer.differentiable "
                             "comes from a separately cited lemma. No lint, lean4checker or mutation test checks the "
                             "literal-to-Lean match.",
                             [P1, "W.moment_curve", "W.nonlinear_rank", "lean:moment_curve_span_exceeds_dimH",
                              "W.dimH_regularity", "W.address_needs_injective", "W.linear_probe_dependent_rows",
                              "W.gram_needs_orth", "lean:address_readout_needs_injective",
                              "lean:linear_probe_needs_independent_rows"]),
    "P2-K16-descriptive": ("fixed", "The panel-1 disposition now says empirical verdicts depend on measured geometric "
                           "literals; only the MDS layout is descriptive.", [P1, GEOM]),
    "P2-K8-chart": ("fixed", "The panel-1 disposition is now partial: predictive agreement does not establish the "
                    "structural premise. The related K8-constancy and K9-param-drift entries are partial too: only "
                    "the ||v|| and ||b|| slopes were re-measured.", [P1, T4]),
    "P2-K8-norm": ("fixed", "The panel-1 disposition is now partial: the Fisher metric varies with width, is only a "
                   "seminorm (it vanishes where p(1 - p) = 0), and its identification with one inner product is "
                   "assumed.", [P1, "R.T4"]),
    "P2-K9-precision": ("fixed", "The panel-1 disposition is now partial: no dtype or numerical-error bound is "
                        "recorded for T4.", [P1, T4]),
    "P2-K16-retrieval": ("fixed", "The panel-1 disposition is rescoped: verdicts come from the logic engine and "
                         "ranking never changes one.", [P1, RETRIEVE, LOGIC]),
    "P2-K2-eps": ("partial", "The panel-1 disposition is now partial: the residual-vs-floor comparison runs through "
                  "informal R.T1_float and is uncertified. The Gram-bound path through the proved R.T1_floor emits "
                  "its literal only when every bound clears the floor by the float margin; on drift-001 none does "
                  "(0 of 288), so R.T1_floor decides nothing there. That count is a fact about this instance, not a "
                  "guarantee, and the margin itself is heuristic. R.T1_floor's premise 0 < ||X|| + ||Y|| is stated "
                  "in the rule; the measured clouds are centred and unit-norm.",
                  [P1, "R.T1_float", "R.T1_floor", GEOM]),
    "P2-K2-reflection": ("partial", "The negative kills define exact_rotation_exists as an orthogonal map (Q Q^T = 1), "
                         "reflections included, so they cover the larger class. The positive float atom "
                         "cross_rotation_within_seed_noise comes from the Procrustes optimum U V^T with no determinant "
                         "correction, so it may be a reflection; it is now glossed 'some orthogonal map', and no rule "
                         "uses det = +1.", [P1, "lean:no_rotation_of_gram_gap", "R.T1_exact", "R.T1_float_within"]),
    "P2-K2-width": ("fixed", "The panel-1 disposition is now partial: R.T1_pad (zero-padding preserves Grams) is "
                    "informal, and since the engine change an informal rule can neither prune nor make a premise set "
                    "INCONSISTENT (pinned by test_padded_chart_reduction_never_prunes).", [P1, "R.T1_pad", LOGIC, TESTS]),
    "P2-K4-lipschitz": ("fixed", "The panel-1 disposition is now partial: ReLU networks reach the kill only through "
                        "informal R.relu.", [P1, "R.relu"]),
    "P2-K8-balanced": ("partial", "The balanced arm was dropped and b is measured (||b|| ~ 0.0094). Panel 3 showed the "
                       "old BiasDominance comment implied label balance gives b = 0; the comment and R.T4n now say "
                       "balance does not ensure it (balanced labels with every prediction p = 0.9 still leave a mean "
                       "logit gradient), and the panel-1 entry is partial.", [P1, T4, "R.T4n"]),
    "P2-K9-seal": ("fixed", "The panel-1 disposition is now partial, matching P2-seal-timestamp.", [P1, T4_SEAL]),
}


def main(adjudication: Path) -> None:
    raw = adjudication.read_bytes()
    adj = json.loads(raw)
    clusters = adj["clusters"]
    ids = [c["id"] for c in clusters]
    missing, extra = sorted(set(ids) - set(D)), sorted(set(D) - set(ids))
    if missing or extra:
        raise SystemExit(f"coverage mismatch: missing={missing} extra={extra}")
    entries = []
    for c in sorted(clusters, key=lambda c: (int(c["claim"].split(",")[0][1:]), c["id"])):
        bucket, reason, refs = D[c["id"]]
        assert bucket in BUCKETS, c["id"]
        entries.append({"id": c["id"], "claim": c["claim"], "models": c["count"], "agreement": c["bucket"],
                        "mechanism": c["mechanism"], "bucket": bucket, "reason": reason, "refs": refs})
    check_refs(entries)
    agreed = [e["id"] for e in entries if e["agreement"] == "AGREED"]
    counts = {b: sum(e["bucket"] == b for e in entries) for b in BUCKETS}
    doc = {"schema": SCHEMA, "panel": "final panel 2 (blind, 26 models)",
           "source_sha256": hashlib.sha256(raw).hexdigest(), "agreed_count": len(agreed),
           "agreed_ids_sha256": agreed_digest(agreed), "single_count": len(entries) - len(agreed),
           "entry_count": len(entries), "buckets": BUCKETS, "counts": counts, "entries": entries}
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(OUT.relative_to(ROOT)), "entries": len(entries), "agreed": len(agreed),
                      "counts": counts}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
