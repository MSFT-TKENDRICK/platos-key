# H01: compact the rows, not the relation

The searched 8-entity core stores **1,228 parameters** in four affine/ReLU
layers and four IR stages. It still stores all 64 relation bits. The two
comparisons are different:

| Comparator | Parameters | Rows | Edges | Layers | Saving vs comparator |
|---|---:|---:|---:|---:|---:|
| Frozen L6 | 1,682 | 575 | 1,107 | 9 | 454 (26.99%) |
| Static greedy, signed grammar | 1,292 | 348 | 944 | 4 | 64 (4.95%) |
| Searched, signed grammar | 1,228 | 348 | 880 | 4 | — |

Grammar gain exceeds the preregistered 15% prediction. Search finds a
strictly cheaper circuit than static greedy **but not a 5% win**. Neither
result is a global optimality, throughput, generalization, or storage-format
compression claim. Objective order is stored parameters, rows, edges, layers.
Every row bias and edge is charged, including zero bias.

## What changed

In `signed-relu/1`, a row `[b, [[k,w], ...]]` denotes
`max(0, b + sum(w * tape[k]))`. Only earlier stages may be referenced.
For example `ReLU(y_j - r_mj)` identifies a *selected missing* incoming
edge. At most one target is selected. On a valid query, subtracting the sum
of these missing-edge indicators from the selected outgoing-edge sum gives
the middle-node walk test in one row. On an UNKNOWN endpoint the walk result
need not be meaningful, but **every row still must be binary** and all
observable outputs and state bits must be correct.

Writes add a selected absent edge or subtract a selected present edge from
the old bit. Hash-consing identical rows shares selectors between writes
and queries without sharing stored coefficients. Greedy takes one ordered
coordinate pass over add template, remove template, left polarity and right
polarity. Search starts there and repeats best improvement over joint
two-coordinate moves until none improves. The same producer, CSE, objective,
envelope and validator serve both. See the [complete 68-candidate
journal](../evidence/l8-campaign.json); the smallest policy uses a missing
right selector, present left selector, and two factored update masks.

The checker does not import the producer. It independently decodes actual
CCRF bytes, verifies every coefficient, field, routing, cost and depth,
and bounds `abs(b)+sum(abs(w)) <= 2^24`. For each of 324 event classes,
Shannon expansion over 64 binary state variables proves each integer
preactivation never reaches 2, **including dead rows**. Canonical decision
diagrams compare all 67 endpoints against independent update/join equations
and the original root, pinned by SHA. Splitting on every state bit actually
read by frozen `MatrixWalk.step` checks the same equations in 24,003 trace
leaves; the join's extrema agree for all completions of unread bits.
Case equality of feedback and readout implies finite-stream equality from
equal state. Separately, binary32 execution matches every recurrent state and
all 416 development readouts scored by the frozen L2 two-oracle evaluator.
There was no L5 confirmation look.

## Reproduce and inspect

From `experiment_platform`, install `.[dev]`, then run:

```shell
python -m cognitive_core.threshold.campaign --out campaign.json
python scripts/record_threshold.py --out subject
python -m pytest tests/test_threshold.py portfolio
```

The [experimental proposal](../evidence/l8-subject/proposal.json) binds the
[IR](../evidence/l8-subject/subject.ir) and [binary image](../evidence/l8-subject/subject.bin)
to a fresh full-domain check against the original root and the exact frozen
comparator. This is **not an L6 promotion**. L6's anchored `build` must first
call the frozen `compile_ir` on the saved IR; `validate` requires
`boolean-stream/1` and permits only ALL/ANY/NOT/COPY. `signed-relu/1` fails
with `unsupported CoreIR schema` before a package or development receipt
exists. `development_proposal` and `import_proposal` therefore have no valid
input. The installed CI probe exercises that failure in an actual adopted
`evidence_session` and checks the ledger head does not advance. No loader,
validator, confirmation mechanism, or release was weakened or replaced.

[Public Vally](https://microsoft.github.io/vally/) `@microsoft/vally` and
`@microsoft/vally-cli` 0.21.0 require no SAML SSO for this deterministic
experiment. In `vally/compaction` install the dependencies in `package.json`
and use the local `vally` executable:

```shell
vally lint -e eval.yaml
vally oracle --eval-spec eval.yaml
vally oracle --eval-spec eval.yaml --no-golden-input
vally experiment run experiment.yaml --executor-plugin ./process-executor --output-dir runs/main --workers 2
vally experiment run experiment-adversary.yaml --executor-plugin ./process-executor --output-dir runs/adversary --workers 2
python check_results.py runs/main runs/adversary --out runs/comparisons.json
```

Use fresh run directories. The full-core stimuli execute the greedy pass or
joint hill-climb again, measuring actual emitted tapes and admitting only
exact IR/image pairs previously qualified by the complete independent checker;
the grader reruns the full-domain check on the submitted threshold subject.
The physical state-cell and walk stimuli measure the entire dependency cones
of next-state bit zero and middle-zero walk, not isolated template costs.
The walk root must implement that particular witness for every valid query.

| Physical cone | L6 | Static | Search |
|---|---:|---:|---:|
| State-cell | 22 | 20 | 22 |
| Walk | 73 | 65 | 65 |
| Full core | 1,682 | 1,292 | 1,228 |

These cones overlap: **do not sum them to measure the core**. Search spends
two more parameters in the isolated state cone than static but saves 64
globally through sharing. Full-core grading takes precedence as preregistered.
`compare_cost.py --stimulus full-core --min-reduction 0.05` checks all three
trials before deciding either claim. Vally's native comparison is pass-rate
only. Wrong readout and false cost must independently be INVALID at their
intended grader sites, not via a process crash. No `--compare` judge is used.

## Boundaries and next experiments

The [signed-row registry](../threshold_proofs/registry.json) distinguishes
the pinned Verus integer lemma and deliberate false postcondition from the
Python universal finite-domain check. The checker/decoder and Python/NumPy
are trusted software; an IEEE implementation proof, arbitrary real or
multi-hot inputs, off-domain behavior, absolute network minimality and task
transfer remain UNKNOWN. The unchanged L7 ten-gate suite still concerns the
L7 subject, not a Verus transcription of this new core.

The [blind portfolio](../portfolio/portfolio-report.json) and
[effect vector](../evidence/l8-effect-vector.json) are separate evidence:
semantic selection does not prove empirical effect orthogonality. Null
transfer axes are not zeros.

Two **unrun, self-scored** residual hypotheses, not selected branches.
Scores in order: frontier value, signal quality, prior plausibility,
generality, time to signal, formalizability, confound resistance;
weights .25/.20/.15/.15/.10/.10/.05. Both clear the preregistered gates;
neither has blind scores, measured latent geometry, or transfer evidence.

| Sub-direction | Scores | Weighted | Falsifiable signal |
|---|---|---:|---|
| Exact local signed-row resynthesis | 4/5/4/3/4/5/4 | 4.15 | Fewer stored edges for the same update cones with identical complete checks; disallow new state or altered storage format. |
| Tied signed coefficient palettes | 3/4/3/4/4/4/3 | 3.55 | Fewer total serialized bytes **including indices, decoder and dictionary**, compared with the same topology; do not rebrand deduplication as fewer affine edges. |
