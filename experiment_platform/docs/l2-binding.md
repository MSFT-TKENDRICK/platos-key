# Binding task v1

The evaluator checks a **known program**: a directed set on eight entities and
one pure query for an exactly two-edge walk. There is no model here. Agreement
with this contract is not algorithm discovery or general cognition.

## What is frozen

`binding/contract-v1.json` is the unmodified authoring input (including 32
independently specified outputs). `binding certify` checks those outputs with a
set intersection and a Boolean adjacency square. These share framing, not a
transition or join. For every direct relation at capacities 1, 2 and 3, it checks
output **and post-state**, crossing all four operation representatives with
both IDs in `{-1, 0, ..., n-1, n}`. The fourth operation is one unknown string;
the two outside IDs represent the low and high invalid classes, not every integer.

| Capacity | States | Valid state/events | Invalid representatives |
|---:|---:|---:|---:|
| 1 | 2 | 6 | 66 |
| 2 | 16 | 192 | 832 |
| 3 | 512 | 13,824 | 37,376 |

At capacity 8 four fixed seeds each generate 2,048 steps. Each original trace
also runs with a bijective entity renaming. These 8,192 original and 8,192
renamed steps are **samples**, not a candidate certificate or an arbitrary-length
theorem. The fixed goldens are run at their declared capacities during the
audit; development also replays them at 8, shifting their upper invalid ID to 8.

[Recorded engineering and control evidence](../evidence/l2-tdd-record.json)
indexes the actual per-event receipts and the pre-freeze counterexamples.

`binding register` checks the installed evaluator against `freeze-v1.json`
**before opening even a new store's epoch**. The manifest contains the complete
L1 epoch document. Its components hold raw contract bytes, LF-normalized Python
source, ccj-1 identities for the two fixed episode schedules, and the decision
rule. The source bundle includes the framing, both oracles, generator, scorer,
receipt/exposure protocol, fixture implementations and artifact identity code.
It does not hash the repository or future compiler. The L1 persistence backend,
Python, OS, architecture and SQLite are execution environment inputs with
per-receipt identities, not part of the task definition. This is not a hermetic
binary/OS attestation. Changes require a new released evaluator; do not update
the lock to make a failing run pass. `succeed_with_bridge` retires v1 using L1
succession, requiring a digest-bound no-carry-forward comparison plan; creating
a plan is **not** evidence that the planned paired comparisons passed.

## CLI and trusted execution

With an initialized `--store DIR` or `COGNITIVE_CORE_STORE`:

```text
cognitive-core binding register
cognitive-core binding inspect
cognitive-core binding certify
cognitive-core binding dataset development
cognitive-core binding read development
cognitive-core binding control ignores-delete -k control-1
cognitive-core binding predictions development --package @pkg.json --input @pred.json -k check-1
cognitive-core binding dataset confirmation --nominee @pkg.json
cognitive-core binding recover RUN_ID --reason "operator verified worker exit"
```

`@pkg.json` and `@pred.json` contain full L1 ArtifactRefs. `binding dataset`
returns a reference; `binding read` returns verified events. The prediction
artifact is ccj-1 (`binding.predictions/1`), with **exactly** `package`, `epoch`,
`dataset` (full references) and `episodes` (ordered arrays of integer triples).
Externally supplied predictions and test controls are development-only.
Scoring commands return the receipt ref, run ID and summary. CLI exit 0 means
the measurement was recorded; inspect **`result.pass`**, not the exit code.

L3's trusted integrator calls
`cognitive_core.binding.protocol.evaluate_runner(store, package, adapter, runner, *, partition, key)`.
Both inputs are verified `ArtifactRef`s. The integrator, not the package, chooses
and identifies the actual adapter; a label alone does not attest execution.
`runner(package_bytes, episode)` gets the verified bytes and a tuple of framed
`(operation, source, target)` events, **no labels or scores**. It must load the
saved model and start empty on every episode. Return one list/tuple of binary
integer triples in event order (not logits, booleans or floats). A trusted
adapter may explicitly raise `TaskFailure` to declare task failure. L2 supplies
no successful model adapter. Never load a candidate-named callback. A label,
prediction artifact, passing oracle cheat or arbitrary graph assertion is not
evidence of a compiled core.

The receipt (`binding.receipt/1`) contains episode/event outcomes and full
references, actual attempt, planned/correct/scored totals and counts, diagnostics
and units. The gate requires every planned event correct; wrong, malformed,
missing, extra, failed or censored rows never improve the denominator. Task and
malformed failures score zero; missing/unobserved outcomes have null scores.
`correct / total` is the lower-bound headline, not accuracy conditional on
completion. Normal attempts count provider episode calls and elapsed measurement
nanoseconds (excludes storage/publication); a dead process has unknown actual
cost, not a fabricated zero. Run, attempt and receipt commit before idempotent
graph publication/closure. Each `Evaluate` binds the L1 attempt, package,
evaluator, epoch, dataset, digested null lever, environment and output. All new
records use standard L1 kinds, so default store/graph replay and backup see them.

## Withholding and recovery

Development is six episodes (32 golden + 384 seeded events); confirmation is
three different fixed seeds (768 events). Neither is an independent statistical
sample of tasks. For one trusted store/epoch the first confirmation access
commits a frozen package and an exposure record before releasing any events.
One confirmation evaluation proposal reserves the entire execution budget,
including on failure. The same key and identical inputs can retrieve the same
receipt after restart; neither a different key nor a different package,
adapter, environment or dataset buys another look. If a worker dies after start,
no automatic re-execution is allowed. Inspect `run list`/`run attempts`; only
after establishing the worker is gone should the operator call `binding recover`.
It finalizes an existing result or marks all unrecoverable observations censored.
Development can use a new occurrence key but prior failures remain in the ledger.

Protocol-withheld is **not sealed**: seeds and implementation are visible to
the machine owner; the single trusted local process has containment **none**.
A copied/pre-exposure store, direct Python access or generic artifact reads are
not access-control boundaries. Restoring a post-exposure backup retains its
nominee and budget. A proposer informed by these answers is contaminated for
future confirmation on the same partition. L2 does not aggregate or authorize
claims across stores, promote candidates, or demonstrate hill-climbing.
