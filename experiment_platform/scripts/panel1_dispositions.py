"""Write evidence/knowledge/panel1-dispositions.json: one disposition per AGREED cluster of the first blind panel.

Usage: python scripts/panel1_dispositions.py <proofs-plan-adjudication.json>

Every AGREED cluster must be covered exactly once. Every reference must resolve: corpus ids (R.*, W.*, H.*) against
corpus.json, ``lean:<name>`` against a ``theorem``/``lemma`` in formal_lean, ``file:<path>`` against the working tree.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "knowledge" / "panel1-dispositions.json"
CORPUS = ROOT / "src" / "cognitive_core" / "knowledge" / "corpus.json"
LEAN = ROOT / "formal_lean" / "CognitiveCoreProofs"
SCHEMA = "knowledge.panel-dispositions/1"

BUCKETS = {
    "fixed": "the statement, proof or code was changed in response",
    "addressed": "the current statement or code already handles it; refs show where",
    "rescoped": "the claim was narrowed so the objection applies only to the broader reading",
    "partial": "handled in part; the reason names the remaining gap",
    "deferred": "valid and not handled here; an open threat",
    "acknowledged": "valid and inherent to the method; no fix is possible here",
    "rebutted": "disagreed with, for the stated reason",
}

T4 = "evidence/knowledge/sealed-forecast.results.json"
T4_SEAL = "evidence/knowledge/sealed-forecast.json"
LOGIC = "src/cognitive_core/knowledge/logic.py"
GEOM = "src/cognitive_core/knowledge/geometry.py"
RETRIEVE = "src/cognitive_core/knowledge/retrieve.py"
GRAPH = "src/cognitive_core/knowledge/graph_build.py"
AUDIT = "evidence/knowledge/lean-axioms.json"
TESTS = "tests/test_knowledge_logic.py"

D = {
    # K1: revival and certification semantics
    "K1-revival": ("fixed", "Revival routes are typed (certified_witness / requires / certified_informal); negating a "
                   "premise only withdraws the kill unless a Lean witness exhibits the escape.", [LOGIC, TESTS, "W.dimH_regularity"]),
    "K1-joint": ("addressed", "A route without a witness is marked 'requires' and lists the other literals that must "
                 "also change, so jointly necessary premises are not presented as individually sufficient.", [LOGIC, "H.drift_power_law"]),
    "K1-semantic-gap": ("partial", "Each rule quotes its exact Lean statement and the Lean names are axiom-audited, but "
                        "English-to-Lean fidelity is reviewed by models, not proved.", [AUDIT, "R.T1_exact"]),
    "K1-disjunction": ("addressed", "killable_by is a list of alternative literal sets (a disjunction) and revival lists "
                       "every negatable leaf separately.", [LOGIC, TESTS]),
    "K1-float-cert": ("partial", "Float Procrustes comparisons use informal rules (no Lean name) and are labelled "
                      "uncertified. The Gram gap is checked in exact rational arithmetic on the stored float values, which "
                      "is exact for those values but not for the unrounded activations. Floor comparisons need a 1e-9 "
                      "relative plus 1e-12 absolute margin either way; that margin is a heuristic, not a proved float "
                      "error bound.", ["R.T1_float", "R.T1_floor", GEOM]),
    "K1-verified-computation": ("deferred", "Finite outputs are recomputed in Python, not proved by verified computation in Lean.", [GEOM]),
    "K1-recompute-scope": ("partial", "Inputs are bound by sha256, but nothing proves the pipeline produced them or that "
                           "empirical premises hold beyond the measured scope.", [GEOM, T4, "H.drift_forecast_mechanistic"]),
    # K2: Gram obstruction
    "K2-eps": ("partial", "Two paths compare floats. (1) The Procrustes residual against the seed floor goes through the "
               "informal R.T1_float and is uncertified. (2) The Gram bound against the floor can fire the proved "
               "R.T1_floor; cross_gram_bound_exceeds_seed_floor is now emitted only when every cross-family bound "
               "clears the floor by the float margin, and on drift-001 none does (certified_above_floor = 0 of 288), "
               "so R.T1_floor decides nothing there. The margin is heuristic, not a proved error bound. "
               "H.exact_rotation still turns on positivity of the exact-arithmetic Gram gap of the stored floats: that "
               "kill is exact for the stored values and says nothing about noise-tolerant agreement, which is "
               "H.rotation_plato_key's job.", ["R.T1_floor", "lean:gram_certificate", "R.T1_float", "H.exact_rotation", GEOM]),
    "K2-width": ("partial", "Exact-rotation rules require matched anchors and equal chart dimension. The unequal-width "
                 "reduction (R.T1_pad, zero-padding preserves Gram matrices) is an informal step, not formalised. "
                 "Since the engine change, informal rules can neither prune a hypothesis nor make a premise set "
                 "INCONSISTENT, so anything routed through R.T1_pad is at most ARGUED.", ["R.T1_exact", "R.T1_pad", LOGIC, TESTS]),
    "K2-zero-guard": ("addressed", "gram_certificate assumes 0 < ||X|| + ||Y||.", ["lean:gram_certificate"]),
    "K2-norm": ("rescoped", "The measured statistic is fixed to centred, trace-normalised clouds; other preprocessing "
                "is out of scope.", [GEOM]),
    "K2-loose": ("addressed", "The exact Procrustes / Bures-Wasserstein residual is computed alongside the Gram bound.", [GEOM]),
    "K2-sharper": ("addressed", "Same as K2-loose: the exact residual is reported, the Frobenius bound is only a certificate.", [GEOM]),
    "K2-reflection": ("partial", "The negative kills use Q * Q^T = 1, which includes reflections. The positive float "
                      "atom cross_rotation_within_seed_noise comes from the Procrustes optimum U V^T with no determinant "
                      "correction, so it may be a reflection; the atom is now glossed as 'some orthogonal map', not a "
                      "rotation, and no rule uses det = +1.", ["lean:no_rotation_of_gram_gap", "R.T1_float_within", "H.rotation_plato_key"]),
    # K3: write rank
    "K3-affine": ("fixed", "Affine writes are separated: a Lean witness shows XW + C can raise rank, so the affine "
                  "hypothesis is POSSIBLE (realisable, not shown to hold in general), not killed. Panel 3 caught an "
                  "earlier text that said SUPPORTED.", ["W.affine_rank", "H.affine_writer_rank", "H.linear_writer_rank",
                                                       "lean:affine_write_can_raise_rank"]),
    "K3-nonlin": ("addressed", "A witness shows a nonlinear write raises rank; the kill covers linear writes only.", ["W.nonlinear_rank", "R.T1r"]),
    "K3-context": ("rescoped", "R.T1r covers one fixed linear W; context-indexed families W(u) are outside it.", ["R.T1r"]),
    "K3-interpretation": ("addressed", "Reading rank as used coordinates is itself a dead hypothesis.", ["H.span_rank_as_usage"]),
    "K3-numerical-rank": ("rescoped", "Rank theorems are exact; the measured numerical rank is a separate empirical "
                          "literal and never instantiates an exact-rank premise.", ["H.span_vs_intrinsic_toy"]),
    "K3-increment": ("rescoped", "R.T1r bounds only the rank of a homogeneous linear write XW. It bounds neither an affine output "
                     "XW + C (X = W = 0, C = 1 raises rank from 0 to 1; W.affine_rank) nor the recipient's post-write "
                     "states R + XW: with R = diag(1, 0) and XW = diag(0, 1), rank(R + XW) = 2 > rank(XW) = 1. The "
                     "rank_increased gloss now says post-write rank is out of scope.", ["lean:linear_write_rank_le", "R.T1r", "W.affine_rank"]),
    "K3-sampled": ("rescoped", "The rank bound is stated for the sampled matrix X only.", ["R.T1r"]),
    # K4: Hausdorff-dimension bound
    "K4-span": ("addressed", "A Lean witness shows a smooth one-dimensional curve whose span is the whole space. Span "
                "dimension is only an upper bound on intrinsic dimension and can exceed it: moment_curve_span_exceeds_dimH "
                "proves one planar example, t -> (t, t^2), with span 2 and Hausdorff dimension at most 1. Larger gaps "
                "are not proved here. Span rank therefore does not measure how many dimensions a representation uses.",
                ["W.moment_curve", "lean:moment_curve_span_exceeds_dimH", "lean:moment_curve_span_top"]),
    "K4-finite": ("addressed", "The bound is on the range of the writer over its full domain R^k, not on sampled states.",
                  ["lean:writer_range_dimH_le_of_locallyLipschitz"]),
    "K4-C1-vs-Lipschitz": ("partial", "The kill uses local Lipschitzness (proved). ReLU networks reach it only through the "
                           "informal R.relu step, so H.msp_dimension_fill_relu is ARGUED, not DEAD.", ["R.Tdim_lip", "R.relu", "H.msp_dimension_fill_relu"]),
    "K4-lemma-name": ("addressed", "All cited names compile against the pinned Mathlib and pass the axiom audit.", [AUDIT]),
    "K4-domain": ("addressed", "The writer domain is R^k in the Lean statement.", ["lean:writer_misses_dense_of_locallyLipschitz"]),
    "K4-toy": ("rescoped", "The kill targets only the reading 'written states fill an open set of R^N' (H.msp_dimension_fill "
               "names it). R.Tdim_lip proves the range has empty interior; R.Tdim_lip_compact proves the image of a compact "
               "donor set is not dense. Neither says the range is non-dense over all of R^k (a locally Lipschitz curve can "
               "have dense range). If the recipient's own reachable states also lie in an image of dimension at most k, "
               "this reading is a strawman: the kill says nothing about matching those states or about task success.",
               ["H.msp_dimension_fill", "R.Tdim_lip", "R.Tdim_lip_compact", "lean:writer_range_interior_empty_of_locallyLipschitz"]),
    "K4-eps": ("deferred", "Dense complement does not rule out an epsilon-cover; epsilon-approximation is not modelled.", ["H.msp_dimension_fill"]),
    # K5: counting
    "K5-trivial": ("rescoped", "R.T2 is cited only for counting distinct writes of a donor-only writer, not information or dimension.", ["R.T2", "H.msp_more_states"]),
    "K5-rule-info": ("rescoped", "Same scope: the bound counts outputs given the donor set; key information is outside it.", ["R.T2"]),
    "K5-infinite-donors": ("partial", "donor_only_distinct_writes_card bounds the image by the donor set as cardinals, so "
                           "infinite donor sets are covered, but for continuum-sized donor sets the bound is vacuous "
                           "(#R = #R^N); dimension, not cardinality, is the binding limit there (R.Tdim_lip).",
                           ["R.T2", "lean:donor_only_distinct_writes_card", "R.Tdim_lip"]),
    # K6: scale-law non-identifiability
    "K6-vacuous": ("addressed", "Non-identifiability is stated for the unrestricted class; polynomials of degree below the "
                   "number of observed sizes are identifiable (R.T3n) and the revival route names that prior class.",
                   ["R.T3", "R.T3n", "H.scale_rule_from_few_sizes"]),
    "K6-distinct": ("addressed", "The Lean statement assumes x* differs from every observed scale (hstar) and injective scales.", ["lean:scale_law_nonidentifiable"]),
    "K6-codomain": ("rescoped", "The scale law is a real-valued summary; representation-valued codomains are out of scope.", ["R.T3"]),
    # K7: two-point extrapolation
    "K7-not-errorbar": ("fixed", "The bound is stated as a worst-case envelope over |f''| <= M; the prior is an explicit design leaf.", ["R.T3b_minimax", "H.error_bars_without_prior"]),
    "K7-multi-point": ("deferred", "Only two-point predictors are covered.", ["R.T3b_exact"]),
    "K7-loose-constant": ("fixed", "The exact minimax constant (M/2)(x-a)(x-b) is proved and attained.", ["lean:extrapolation_minimax_exact", "R.T3b_exact"]),
    "K7-M-sign": ("addressed", "Every minimax theorem assumes 0 <= M.", ["lean:extrapolation_minimax"]),
    "K7-near-boundary": ("addressed", "The bound (M/2)(x-a)(x-b) is explicit, so its vanishing near b is visible, not hidden.", ["R.T3b_exact"]),
    "K7-M-unknown": ("partial", "M is a declared design prior for the minimax bound; without a prior the error-bar "
                     "hypothesis is dead. Forecast nodes that estimate M from observed widths carry certified:false.",
                     ["H.error_bars_without_prior", "R.T3b_none", GRAPH]),
    "K7-logspace": ("addressed", "The curvature prior is stated in log-value versus log-width coordinates.", ["H.better_two_point_extrapolator"]),
    # K8: bias-dominance mechanism (tested by the sealed T4 run)
    "K8-nondegenerate": ("fixed", "sep_not_power_law_nat assumes kappa*c != 0, b != 0, v != 0 and m b + v != 0 for every "
                         "positive integer m.", ["lean:sep_not_power_law_nat", "R.T4"]),
    "K8-asymptotic": ("addressed", "The -1 exponent is a separate limit theorem; the forecast uses the full formula.", ["R.T4a", T4_SEAL]),
    "K8-kill1-misformalized": ("addressed", "The kill is 'not an exact power law for all widths', separate from the asymptotic exponent.", ["R.T4", "R.T4a"]),
    "K8-constancy": ("partial", "T4 re-measured ||v|| and ||b|| at the held-out widths: log-log slopes -0.0026 and "
                     "-0.0018 over six widths (S2). A linear slope fit does not exclude non-monotone variation, and the "
                     "constant c and the angle rho were not tested for constancy the same way.", [T4]),
    "K8-norm": ("partial", "Lean is stated in any inner-product space; T4 measures premises in the p(1-p)-weighted "
                "logit (Fisher) metric. That metric depends on the model's predictions, so it varies with width, and its "
                "identification with one fixed inner product across widths is assumed, not proved. Even at one width "
                "it is only a seminorm: saturated predictions (p in {0, 1}) give weight 0, so a nonzero logit change can "
                "have zero norm. No formal bridge from this seminorm to the Lean inner product is given.", ["R.T4", T4]),
    "K8-Adam": ("partial", "Adam only produced the checkpoints; the mechanism concerns the KL-calibrated plain-gradient "
                "treatment step. Other optimisers and training regimes are untested.", [T4, "H.drift_forecast_mechanistic"]),
    "K8-chart-premise": ("partial", "The premise-derived forecast lands within 0.5-0.7% of the held-out means (S4). That is "
                         "predictive agreement, not a structural test that the chart premise holds.", [T4]),
    "K8-linearization": ("addressed", "Linearisation gap at the held-out widths is at most 2.9e-4 relative (S5).", [T4]),
    "K8-balanced": ("partial", "The balanced arm was dropped and b is measured directly (||b|| ~ 0.0094). Label balance "
                    "never implied b = 0: with balanced labels and every prediction p = 0.9 the mean bias gradient is "
                    "0.4. The BiasDominance comment now says so; nothing measured depends on balance.", [T4]),
    "K8-bias-zeroed-weak": ("addressed", "T4 tests the absolute decline of full_grad (x1.04 and x1.05 of forecast), not "
                            "only a ratio; the no-bias arm stays flat (S1).", [T4]),
    "K8-v-scaling": ("addressed", "v is measured as a logit-space change via jvp, not a parameter-gradient norm (S2).", [T4]),
    "K8-bounds-region": ("addressed", "Held-out widths 16384 and 65536 lie far above the fitted n* ~ 1395.", [T4_SEAL]),
    # K9: sealed-test design
    "K9-balanced": ("partial", "Same as K8-balanced.", [T4]),
    "K9-dof": ("partial", "Script, criteria, aggregation (seed mean) and forecasts were hash-sealed in one commit pushed "
               "before the results commit. As K9-seal-timestamp says, that orders publication, not the start of "
               "training, and the receipt is self-reported.", [T4_SEAL]),
    "K9-rho": ("fixed", "rho is measured in logit space: 0.105-0.117 at the held-out widths, not 0 by construction.", [T4]),
    "K9-form": ("partial", "The two-parameter form was chosen after seeing drift-param-001; the held-out widths are 4x and "
                "16x beyond the fit, but only one alternative form and a local-slope baseline were sealed.", [T4_SEAL, T4, "H.drift_forecast_mechanistic"]),
    "K9-criteria": ("partial", "The x1.5 band is loose. Observed errors were x1.04 and x1.05 against x3.2 and x8.9 for the "
                    "power law, but the mechanistic forecast is biased ~4-5% low, outside the 3-seed intervals; the "
                    "measured-rho forecast is within 0.5-0.7%.", [T4, "H.drift_forecast_mechanistic"]),
    "K9-seal-timestamp": ("partial", "GitHub recorded branch_creation for seal commit 388b210 at 2026-12-09T01:32:55Z, "
                          "before the results commit. This orders publication, not the start of training, and the "
                          "receipt is reported by the author, not independently audited.", [T4_SEAL]),
    "K9-premise-recheck": ("fixed", "b, v, rho, n* and the linearisation gap were re-measured at the new widths (S2, S4, S5).", [T4]),
    "K9-precision": ("partial", "3-seed t-intervals are reported for every forecast width; dtype and floating-point error "
                     "are not recorded in the results.", [T4]),
    "K9-batch-var": ("partial", "Only seed-to-seed spread was measured (about +-1% at 16384 and +-0.3% at 65536). "
                     "Batch-to-batch variance of the treatment step under a fixed seed was not.", [T4]),
    "K9-param-drift": ("partial", "||v|| and ||b|| were re-measured at the held-out widths (S2; log-log slopes -0.0026 and "
                       "-0.0018), but batch label imbalance, the constant c, the angle rho and Adam's effective step were "
                       "not tested for stationarity the same way, and non-stationarity beyond 65536 is untested (see "
                       "K8-constancy).", [T4]),
    # K10: address readout
    "K10-readout-class": ("fixed", "R.T5 claims existence of an unrestricted readout only. Linear readouts are a separate "
                          "rule (R.T5lin), on which H.probe_fit_semantics is decided.",
                          ["R.T5", "R.T5lin", "H.probe_accuracy_semantics", "H.probe_fit_semantics"]),
    "K10-controls": ("deferred", "Control design and paired uncertainty are not modelled.", ["H.probe_accuracy_semantics"]),
    "K10-shuffled": ("rescoped", "Target-agnosticism is the point: injectivity cannot explain a shuffled-control drop.", ["lean:address_readout_target_agnostic"]),
    "K10-nonempty": ("addressed", "Both readout theorems assume [Nonempty T].", ["lean:address_readout_exists"]),
    # K11: probe calibration
    "K11-noise": ("partial", "The noisy identity gives the error exactly as the pseudo-inverse image of the noise. No "
                  "norm bound is proved: with A = diag(1, eps), noise (0, eps) gives error (0, 1), so a full-rank but "
                  "ill-conditioned probe set amplifies noise by 1/sigma_min.", ["R.T6n", "lean:probe_calibration_noisy"]),
    "K11-local-linearity": ("addressed", "Killers require linearity on the probed region and a query inside it.", ["H.no_rule_random_guess", TESTS]),
    "K11-wording": ("addressed", "Probe access is an explicit premise (full-rank, noiseless probes).", ["H.no_rule_random_guess"]),
    "K11-probe-count": ("fixed", "Fewer probes than dimensions makes A^T A singular (R.T6b); for centred probes, at most "
                        "as many probes as dimensions already does (R.T6z).", ["R.T6b", "R.T6z", "W.calibration_nonid"]),
    "K11-inverse": ("rescoped", "Identifying the map is not claimed to reach a target state.", ["R.T6"]),
    "K11-affine": ("deferred", "Calibration is linear; affine offsets are not modelled.", ["R.T6"]),
    "K11-context": ("deferred", "Context-dependent responses are not modelled.", ["R.T6"]),
    # K12: donor pairs
    "K12-a-context-blind": ("fixed", "R.T7a kills only donor-only writers into context-blind recipients; a witness lifts "
                            "it when the readout reads context.",
                            ["R.T7a", "W.donor_write_context_readout", "H.context_blind_donor_pairs"]),
    "K12-b-wording": ("rescoped", "R.T7b now states only (h + d) - h = d.", ["R.T7b"]),
    "K12-c-distance-sign": ("rescoped", "No claim about sign accuracy or the 50% level is made.", ["R.T7a"]),
    "K12-additive": ("partial", "The write-site kill is algebraic: a Lean witness shows context-dependent displacement, so "
                     "additivity is not forced. Whether the toy writes were additive was not measured as a literal (the "
                     "harness reports 87.76% vs 49.48% interaction accuracy descriptively), so no measured "
                     "¬displacement literal backs the kill.", ["H.additive_context", "W.interaction"]),
    # K13: span writes
    "K13-RMSE-gap": ("rescoped", "R.T8 is a hidden-space statement only.", ["R.T8"]),
    "K13-lossless-def": ("rescoped", "R.T8b concerns the orthogonal-projection decoder only.", ["R.T8b"]),
    "K13-additive": ("rescoped", "R.T8 covers replacement writes w in U.", ["R.T8"]),
    "K13-centering": ("partial", "Clouds are centred before charting; the Lean statement uses a linear subspace U, not an affine span.", ["R.T8", GEOM]),
    # K14: chart
    "K14-chart-rank": ("partial", "The drift-001 chart comes from the earlier harness (representation-writer harness.py, "
                       "class Chart), which is not in this repository: it centres, scales by ||H||_F / sqrt(n), keeps "
                       "singular values above anchor_rtol * s_max and uses basis V_keep U_keep^T, a truncated-SVD partial "
                       "polar factor rather than (HH^T)^(-1/2). The reference cannot be checked from here. MDS is display "
                       "only.", [GEOM]),
    "K14-scale": ("addressed", "All clouds share centring and trace normalisation.", [GEOM]),
    "K14-anchor-span": ("deferred", "Behaviour off the anchor span is not modelled.", ["H.span_lossless_chart"]),
    "K14-quotient": ("rescoped", "Comparisons are made up to the orthogonal orbit, which is exactly what Gram statistics see.", ["R.T9"]),
    # K15: verification process
    "K15-numpy": ("addressed", "NumPy checks only show non-vacuity on concrete numbers; universality comes from Lean.", [TESTS]),
    "K15-sorry-ci": ("addressed", "The audit rejects sorryAx and non-standard axioms transitively and must-fail fixtures are rejected.", [AUDIT]),
    "K15-faithfulness": ("partial", "Rules quote the Lean statement; fidelity is checked by blind model review, not proved.", [AUDIT]),
    "K15-statement-gaming": ("partial", "Axiom audit and witnesses catch some vacuity; local definitions and over-strong premises are reviewed, not proved.", [AUDIT]),
    "K15-llm-review": ("acknowledged", "Model review is correlated evidence, not certification.", []),
    "K15-joint-vacuity": ("partial", "Where a Lean witness exists it exhibits a route's literals together in one model "
                          "(certified_witness), but each witness's holds list is author-written: the match from literal to "
                          "Lean conjunct is reviewed, not mechanised. Panel 3 found literals with no Lean conjunct; the "
                          "realisable halves of W.address_needs_injective and W.linear_probe_dependent_rows and "
                          "¬donor.compact_domain of W.dimH_regularity are now Lean conjuncts, while writer.donor_only there "
                          "holds only by the map's type. Routes without a witness are marked 'requires' and are not claimed "
                          "jointly satisfiable. Local-definition linting, lean4checker and mutation tests are not run.",
                          ["W.donor_write_context_readout", "W.dimH_regularity", "W.address_needs_injective",
                           "lean:address_readout_needs_injective", "W.linear_probe_dependent_rows", LOGIC]),
    "K15-degenerate-witness": ("partial", "Several witnesses are minimal (1x1 or scalar) models; they show possibility, not typical behaviour.", ["W.gram_not_identity", "W.affine_rank"]),
    "K15-necessity-infeasible": ("addressed", "Necessity is not a mandatory gate; routes without a witness are marked 'requires'.", [LOGIC]),
    "K15-pipeline-binding": ("partial", "Hashes bind measurements to result files and scripts; the bytes-to-premise chain is not verified.", [T4, "H.drift_forecast_mechanistic"]),
    "K15-status-undefined": ("addressed", "Eight statuses with fixed precedence (INCONSISTENT > DEAD > REFUTED > SUPPORTED > "
                             "POSSIBLE > ARGUED > KILLABLE_BY > OPEN), plus separate strength and pruning axes.", [LOGIC]),
    # K16: knowledge graph and retrieval
    "K16-entailment": ("partial", "Typed, scoped literals with forward chaining over proved Horn rules; no quantifier-aware entailment.", [LOGIC]),
    "K16-MDS-curvature": ("addressed", "The positive-eigenvalue share of the 2-D embedding is reported; MDS is display only.", [GEOM]),
    "K16-descriptive": ("rescoped", "The MDS layout and field coordinates are descriptive and decide nothing. Empirical "
                        "verdicts do depend on measured geometric literals (Gram gaps, Procrustes residuals, TwoNN "
                        "estimates), recomputed from sha256-bound inputs.", [GEOM, LOGIC]),
    "K16-truth-maintenance": ("partial", "The graph is rebuilt from the current corpus and evidence and verify checks the digest; "
                              "there are no as-of views or supersession records beyond git history.", [GRAPH]),
    "K16-BW-equals-Procrustes": ("acknowledged", "They are the same quantity computed two ways as an arithmetic cross-check, not independent evidence.", [GEOM]),
    "K16-plato-null": ("deferred", "No untrained or random-feature null baseline is run.", ["H.seed_convergence"]),
    "K16-schema-gaps": ("partial", "Measurements and evidence pointers exist; Run, Probe and Artifact are not first-class entities.", [GRAPH]),
    "K16-flags-declared": ("partial", "Empirical literals come from measurement files; design premises are still declared.", [LOGIC]),
    "K16-anchor-dim": ("deferred", "24 anchors cannot establish manifold dimension; no dimension claim is made from them.", [GEOM]),
    "K16-overbuilt": ("rebutted", "The hypergraph is a user requirement for graph-RAG; verdicts come from the flat corpus and the graph is a derived export.", [LOGIC, GRAPH]),
    "K16-degenerate-gram": ("addressed", "Non-finite values raise instead of being recorded.", [GEOM]),
    "K16-retrieval-candidates": ("rescoped", "Retrieval prints verdicts computed by the logic engine from the corpus, with a "
                                 "footer stating only cited rules and evidence are established; ranking never computes or "
                                 "changes a verdict.", [RETRIEVE, LOGIC]),
    "K16-no-eval": ("partial", "A recall@k benchmark on author-written queries measures retrieval of cited evidence; no "
                    "evaluation shows the graph improves hypothesis formation.", [RETRIEVE, "evidence/knowledge/retrieval-benchmark.json"]),
    "K16-status-vocab": ("partial", "Logic status, strength and pruning are separate; lifecycle states are not modelled.", [LOGIC]),
    "K16-quantitative-premises": ("partial", "Numeric criteria are checked by the scripts that emit literals; the checker sees booleans only.", [T4, "H.drift_forecast_mechanistic"]),
    "K16-provenance-binding": ("partial", "Measurements, seals and snapshots carry sha256; not every graph node is hash-bound.", [T4, GEOM]),
}


def _lean_names() -> set[str]:
    pat = re.compile(r"^\s*(?:theorem|lemma)\s+([A-Za-z_][\w.']*)", re.M)
    return {m for f in LEAN.rglob("*.lean") for m in pat.findall(f.read_text(encoding="utf-8"))}


def check_refs(entries: list[dict]) -> None:
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    ids = {x["id"] for k in ("rules", "witnesses", "hypotheses") for x in corpus[k]}
    # Only theorems a rule or witness cites (lean or also) become graph nodes, so only those can be objection targets.
    cited = [[*([x["lean"]] if isinstance(x.get("lean"), str) else x.get("lean") or []), *x.get("also", ())]
             for k in ("rules", "witnesses") for x in corpus[k]]
    lean = _lean_names() & {t for c in cited for t in c}
    bad = []
    for e in entries:
        for ref in e["refs"]:
            if ref.startswith("lean:"):
                ok = ref[5:] in lean
            elif ref[:2] in ("R.", "W.", "H."):
                ok = ref in ids
            else:
                ok = (ROOT / ref).is_file()
            if not ok:
                bad.append((e["id"], ref))
    if bad:
        raise SystemExit(f"unresolved refs: {bad}")


def agreed_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def main(adjudication: Path) -> None:
    raw = adjudication.read_bytes()
    adj = json.loads(raw)
    agreed = [c for c in adj["clusters"] if c["bucket"] == "AGREED"]
    ids = [c["id"] for c in agreed]
    missing, extra = sorted(set(ids) - set(D)), sorted(set(D) - set(ids))
    if missing or extra:
        raise SystemExit(f"coverage mismatch: missing={missing} extra={extra}")
    entries = []
    for c in sorted(agreed, key=lambda c: (int(c["claim"][1:]), c["id"])):
        bucket, reason, refs = D[c["id"]]
        assert bucket in BUCKETS, c["id"]
        entries.append({"id": c["id"], "claim": c["claim"], "models": c["count"], "mechanism": c["mechanism"],
                        "bucket": bucket, "reason": reason, "refs": refs})
    check_refs(entries)
    counts = {b: sum(e["bucket"] == b for e in entries) for b in BUCKETS}
    doc = {"schema": SCHEMA, "panel": "proofs-plan panel 1 (blind, all available models)",
           "revision": "entries revised where final panel 2 showed the earlier disposition overclaimed; see panel2-dispositions.json",
           "source_sha256": hashlib.sha256(raw).hexdigest(), "agreed_count": len(entries),
           "agreed_ids_sha256": agreed_digest(ids), "single_count": adj.get("single_count"),
           "buckets": BUCKETS, "counts": counts, "entries": entries}
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(OUT.relative_to(ROOT)), "agreed": len(entries), "counts": counts}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
