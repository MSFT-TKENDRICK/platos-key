# Knowledge layer: proofs, verdicts and a hypergraph for graph RAG

`cognitive_core.knowledge` records what the representation-writing experiments
have shown, which hypotheses those results rule out, and why. It compiles the
results into a typed hypergraph that graph-RAG retrieval can query before a
model-space-programming (MSP) writer is designed or trained. Use it to check a
hypothesis or a writer design *before* running an experiment, and to retrieve
cited context when forming a new hypothesis.

It is a research aid, not a proof that any hypothesis is true of real models.
The [limits](#limits) section explains why.

## What is modelled

| Piece | Where | Meaning |
|---|---|---|
| Atoms and literals | `corpus.json` `atoms` | named propositions, each with a gloss; a literal is an atom or its negation, optionally scoped (`atom@scope`) |
| Rules | `corpus.json` `rules` | Horn rules `premises => conclusion`; each cites Lean theorems, or is marked informal |
| Witnesses | `corpus.json` `witnesses` | Lean-proved models where the listed literals hold together; they show a premise is needed, or that a claim is possible |
| Hypotheses | `corpus.json` `hypotheses` | a claim literal, assumed literals, a form (universal or existential) and an optional data scope |
| Lean proofs | `formal_lean/CognitiveCoreProofs/*.lean` | Lean 4 + Mathlib; `audit-lean` compiles them, allows only `propext`, `Classical.choice` and `Quot.sound`, and checks that must-fail fixtures (`sorry`, custom axioms) are rejected |
| Measurements | `evidence/knowledge/geometry-snapshot.json` | boolean literals measured on named toy datasets |
| Sealed forecast | `evidence/knowledge/sealed-forecast*.json` | drift predictions committed before the measurement, then scored |
| Panel objections | `evidence/knowledge/panel*-dispositions.json` | blind multi-model review findings and how each was handled |

The verdict engine forward-chains the proved rules and gives every hypothesis
one status, in this order of precedence:

`INCONSISTENT > DEAD > REFUTED > SUPPORTED > POSSIBLE > ARGUED > KILLABLE_BY > OPEN`

- **DEAD**: the assumptions and machine-checked rules entail the claim's negation, or a Lean witness satisfies the assumptions and the negated claim. The hypothesis is pruned; `revival` lists which premise would have to change.
- **REFUTED** or **SUPPORTED**: a measurement on the hypothesis's own scope decides it. This holds only on that dataset.
- **POSSIBLE**: a Lean witness exhibits the assumptions together with the claim. That makes the claim possible, not true.
- **ARGUED**: only an informal (unchecked) step decides it, so it is not pruned.
- **KILLABLE_BY** and **OPEN**: undecided. `killable_by` lists decidable literals that would kill the hypothesis.

Strength (`formal` or `empirical`) and pruning (`a_priori`, `conditional`) are
separate fields. Run `verdicts` for the current table.

## The hypergraph and the geometry

`graph_build.py` builds n-ary typed edges. The node kinds are Literal, Rule,
Witness, LeanTheorem, LeanAudit, Hypothesis, Verdict, Measurement, Evidence,
Corpus, Snapshot, Checkpoint, Cell, Family, Forecast, Objection and File (an
evidence file or script an objection cites). The
relation kinds are Entails, ProvedBy, Witnesses, Contradicts, Judges, Decides,
Revives, Measures, Asserts, Concerns, Poses, Charted, InCell, OfFamily, Near,
Trajectory, Forecasts and Objects.

The geometry is held as manifold data:

- **Checkpoints** record each family, width and seed with its TwoNN intrinsic dimension, participation ratio, numerical rank, RMS drift and a classical-MDS chart position. `geometry.py` and `manifold.py` compute these.
- Checkpoints group into **Cells** (one family at one width) through InCell edges.
- A **Trajectory** hyperedge orders a family's cells by width.
- **Near** edges join each checkpoint to its three nearest checkpoints under the Procrustes (Bures-Wasserstein) distance between centred, unit-norm representation clouds.
- **Forecast** nodes carry T3b error bars computed from an *estimated* curvature M, so they are marked `certified: false` and retrieval labels them `conditional_bound`, never `bounded`. Forecasts with no curvature envelope carry its value (`not_estimated` or `zero_curvature`) and link both R.T3b_upper and R.T3b_none with the edge premise "none established": no error bar was established, and none is ruled out unless the admissible curves have unbounded curvature. That is necessary, not sufficient: {sin(n x)/n} has unbounded curvature yet a finite bar, so R.T3b_none needs `prior.curvature_unbounded`, a class containing every quadratic bump c (x - a)(x - b) through the two observed sizes.

`build --store DIR` ingests the graph into an `ExperimentStore`. `verify`
re-derives the digest and checks the store against the current corpus and
evidence.

## Graph RAG

`query` seeds with BM25 over node text, then expands along typed relations
within a budget. It returns a context pack in which every item cites its rules,
Lean theorem names, witnesses or evidence pointers. Hypotheses carry their
verdict, revival conditions, kill sets and any **open panel threats**
(objections bucketed partial, deferred or acknowledged), including threats on
the rules and witnesses their verdict cites, tagged "(via R.X)". A REFUTED
reason also lists the hypothesis's results in every other scope.

Exports for other pipelines: `--format hif` (Hypergraph Interchange Format
JSON), `nt` (N-Triples), `jsonl` (one registry record per hypothesis, rule,
witness, forecast and objection; hypothesis records include `argues`,
`argued_killable_by` and `open_threats`, forecast records their `premise`) and
`graph`.

## Commands

These were run on Windows ARM64 (Python 3.13) from `experiment_platform`, with
`$env:PYTHONPATH="$PWD\src"`. After `pip install -e .` the
`cognitive-core-knowledge` entry point is equivalent.

```powershell
python -m cognitive_core.knowledge.cli verdicts
python -m cognitive_core.knowledge.cli query "can a small donor writer fill a larger model's state space" -k 3 --hops 1 --budget 6
python -m cognitive_core.knowledge.cli check --assume writer.donor_only writer.locally_lipschitz dim.donor_lt_recipient --claim written_states_fill_open_set --form existential
python -m cognitive_core.knowledge.cli preflight --design writer.donor_only writer.locally_lipschitz dim.donor_lt_recipient --goal written_states_fill_open_set
python -m cognitive_core.knowledge.cli suggest
python -m cognitive_core.knowledge.cli export --format jsonl --out registry.jsonl
python -m cognitive_core.knowledge.cli build --store $env:TEMP\kgstore
python -m cognitive_core.knowledge.cli verify --store $env:TEMP\kgstore
```

`check` and `preflight` on the example design return DEAD (formal, a_priori),
citing `writer_range_interior_empty_of_locallyLipschitz`. A locally Lipschitz
writer that reads only a lower-dimensional donor cannot fill an open region of
the recipient's state space.

`audit-lean` recompiles and re-audits the proofs (200-520 s observed). It needs the
Lean toolchain from `formal_lean/lean-toolchain`.

The tests are `tests/test_knowledge_{logic,graph,geometry,lean_axioms}.py`.

## Reviews

Three blind panels reviewed the corpus, proofs and dispositions. In Panel 1, 24 of 26 models
returned reviews, which produced 112 agreed clusters. Panel 2 ran on 26 models
and produced 48 clusters: 33 agreed (raised by two or more models) and 15
raised by a single model, each kept only after a disproof attempt. Each cluster carries a bucket:
fixed, addressed, rescoped, partial, deferred, acknowledged or rebutted.
`scripts/panel{1,2}_dispositions.py` regenerate the disposition files and
check that every reference resolves to a graph node or an existing file.

Panel 3 checked the panel-1 and panel-2 dispositions themselves and disputed
31 of them; `evidence/knowledge/panel3-verification.json` records each
dispute, its outcome and the single-model findings with their proof checks.
It led to these changes:

- **Engine contract.** Informal rules now yield only ARGUED,
  `argued_killable_by` and `informal_conflicts`. They can neither prune a
  hypothesis nor make one INCONSISTENT. The tests
  `test_only_machine_checked_conflicts_make_a_hypothesis_inconsistent` and
  `test_padded_chart_reduction_never_prunes` pin this.
- **Centred Gram witnesses.** The old 2x2 obstruction witness failed after
  centring. `W.gram_needs_orth` now cites a column-centred 3x2 witness and
  `W.gram_not_identity` a centred 2x1 one.
- **Lean witnesses carry both halves.** `address_readout_needs_injective`
  and `linear_probe_needs_independent_rows` now also prove the realisable
  half (a constant readout, the zero weight vector), and
  `dimH_bound_needs_regularity` proves the noncompact domain, so these
  witness literals are Lean conjuncts rather than author claims.
- **File nodes.** Objections that cite an evidence file now have an edge to it.
- **Downgrades.** Many dispositions moved from fixed or addressed to partial,
  rescoped or acknowledged (listed in `P2-dispositions-general`), and several
  texts that overclaimed were corrected (for example, H.affine_writer_rank is
  POSSIBLE, not SUPPORTED).

Panel 4 (26 models, 57 entries) reviewed the post-panel-3 revisions and the
panel-3 outcomes; `panel3-verification.json` records it under `panel4`.
`scripts/panel_adjudicate.py 3|4` regenerates both panels' tallies from the raw
answers, packets and canary tokens copied into `evidence/knowledge/`.

- **Exclusions.** A section's votes are dropped when its canary token is
  missing or wrong (grok-4.6 failed all sections, mai-code-1.1-flash S3-S8,
  claude-haiku-4.5 S6); claude-haiku-4.5 and mai-code-1.1-flash answered per
  claim and are not counted. An entry needs 5 counted disputes to require an
  answer.
- **Parser fix.** The first adjudication under-read answers joined with ` || `
  (claude-haiku-5.5 and claude-opus-5.5 counted 8 and 13 of 57 entries) and
  read only one id per finding header. Fixing both added those entries, flipped
  one claude-opus-5.5 vote to DISPUTE and added one panel-3 dispute
  (gemini-4-carbon, P2-dimH-witness); the panel-3 dispute count stays 31.
- **Majority-disputed.** File-only objections did not reach hypotheses: full
  repo-path refs now link to dependent hypotheses (P2-K9-batch-var reaches
  H.drift_forecast_mechanistic), and other file-only objections are
  engine-wide. Forecasts were labelled bounded: Forecast nodes and registry
  records now carry `bounded: false` with a conditional bound and open
  objections. Retrieval: IDF covers only the searchable kinds and the cause of
  recall moves is not isolated; P2-retrieval-adequacy stays partial.
- **Other revisions.** New Lean witnesses (`moment_curve_span_exceeds_dimH`,
  `affine_write_can_raise_rank_not_linear`,
  `interaction_displacement_not_additive`,
  `recipient_state_adds_writes_not_donor_only`), `zero_curvature` at or below
  the rounding tolerance, per-scope `argued_killable_by`, and scoped
  `suggest()` routes (`H@scope`).

The revisions made after panel 4 (`post_panel4_revisions`) are unreviewed:
there is no panel 5.

## Limits

- **Faithfulness.** The Lean proofs check the Lean statements. Whether a rule's English gloss and literals match its Lean statement is reviewed by hand and by the panels, not by a machine. This is the weakest link.
- **Premise-relative kills.** DEAD means "dead under these declared premises". `revival` lists what would revive the hypothesis.
- **Toy evidence.** Empirical verdicts come from small µP-trained toy networks (Adam, one task, three seeds) and hold only on that dataset.
- **Forecast bounds.** The T3b bounds use an estimated curvature M, so they are not certified.
- **Witnesses.** The witnesses are tiny and exact (the Gram witnesses are centred 3x2 and 2x1 clouds), not typical data. Each witness's `holds` list is author-written; only some literals are Lean conjuncts, and no linter or mutation test checks the match.
- **Retrieval.** BM25 recall@1 on 15 author-written queries is 0.733 (0.933 with `kinds=['Hypothesis']`), and recall@3 is 0.867 (1.0). Recall@1 is not a quality measure: IDF covers the searchable kinds (`retrieve.SEARCHABLE`, objections included), and recall@1 has moved after every review revision that edited indexed corpus text, with no change to the scoring code. Seed hypotheses with `kinds=['Hypothesis']` and k >= 3; over all kinds recall stays below 1.0 even at k = 6. See `evidence/knowledge/retrieval-benchmark.json`.
- **Panel clustering.** Clustering is regex-assisted and judged by one adjudicator.
- **Sealed forecast.** The mechanistic T4 forecast passed its sealed x1.5 band, but both point forecasts fall below the observed 95% intervals (observed/forecast 1.043 and 1.049); it is biased low by about 4-5%. One task, µP, Adam, three seeds, a post-hoc functional form and a self-attested seal. The loader admits the sealed result only if the seal and results files still match the recorded (LF-normalised) SHA-256 digests and agree on P1, P2 and the literal; that detects later edits, not a seal written after the fact.
- **Fisher bridge.** The T4 Lean lemmas use a fixed inner product; the measured metric is a width-dependent Fisher seminorm. That bridge is not proved.
