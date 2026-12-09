# Cognitive-core experiment platform: layers 1 through 7

The durable control plane hosts an independent frozen evaluator and a compiler
for bounded directed relational memory. The initial core is a known program
lowered to hand-constructed ReLU weights, not a trained model.

Status: layer 7 adds [scoped formal assurance](docs/l7-formal-assurance.md):
pinned Verus proofs, saved-core stream composition, finite-capacity and error
bounds, explicit limitations and installed proof receipts. This is not a new
scientific capability or a Vally evaluation/search campaign.
[Measured development search](docs/l5-campaign.md)
adds real OpenFeature-assigned generation controls, complete step equivalence,
generic circuit optimization and externally metered durable restart. The measured
best ties the static greedy baseline; this is not a meta-improver win or a new release.
[Versioned L6 refinement](docs/l6-refinement.md) adds an explicit local,
cost-only promotion authority with fresh equivalence evidence, forward-only
recovery and anchored restore. Improver comparisons remain future work.
See [the local Git broker](docs/l4-broker.md)
for the first installed compile/evaluate/authorize/promote/recover/restore composition
and its trusted-local limits. L5 leaves that confirmed main unchanged.
See [the compiler and saved runner](docs/l3-compiler.md)
for the package interface, evidence, and limits. See [the binding protocol](docs/l2-binding.md)
for the evaluator entry points, evidence limits and restart behavior; see `docs/l1-design.md` for the L1
formats, invariants, public interfaces and intentional limitations, and
`evidence/l1-tdd-record.json` for the red/green and outer-loop decision record.
The [knowledge layer](docs/knowledge-layer.md) (`cognitive-core-knowledge`)
records the representation-geometry results as Lean-backed rules and verdicts,
in a typed hypergraph that graph RAG can query. It prunes hypotheses that the
proofs rule out before anyone runs them.

## Trust profile (read this first)

Every store, run and manifest records the one supported profile:

```json
{"profile": "single-trusted-local-process", "version": 1, "containment": "none"}
```

Hashes, hash chains and SQLite triggers are **tamper evidence inside a trusted
process**. They do not stop the owner of the store from rewriting and
re-hashing everything. A writable directory or a Python subprocess is **not** a
sandbox. Windows ARM64 is the only host the tests were run on locally; Linux
results come from CI only.

## Install and use

```powershell
cd experiment_platform
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev,campaign]"
.\.venv\Scripts\python -m pytest
```

On Linux or macOS use `.venv/bin/python` in place of `.\.venv\Scripts\python`.
The numeric runner uses NumPy; the control plane and evaluator use the standard library. `pytest` and
`setuptools` are pinned in `pyproject.toml`.
The optional `campaign` extra pins OpenFeature SDK 0.10.0 and psutil 7.2.2.
The standalone numeric runtime neither imports nor requires OpenFeature.

## CLI quickstart

Global options come before the subcommand. Commands that create distinct
occurrences need `-k KEY` (an idempotency key): repeating one with the same key and
the same content returns the original result, and the same key with different
content is an error. (`artifact put` is content-addressed and needs no key.)

The sequence below was run as written on Windows ARM64 (PowerShell 7).
Structured arguments are strict JSON; `@file` reads the JSON from a file.

```powershell
$env:COGNITIVE_CORE_STORE = "C:\data\store"          # or pass --store DIR before the subcommand
cognitive-core init
'{"candidate":1}' | Set-Content spec.json -NoNewline
$ref = (cognitive-core artifact put --json "@spec.json" --schema demo.spec/1 | ConvertFrom-Json).result.ref
$artifact = $ref | ConvertTo-Json -Compress
cognitive-core entity declare spec/1 Spec --artifact $artifact -k declare-spec-1   # replayed=false
cognitive-core entity declare spec/1 Spec --artifact $artifact -k declare-spec-1   # replayed=true, same event
cognitive-core ledger head                    # pin this value somewhere you control
cognitive-core graph sync
cognitive-core store verify
cognitive-core store backup D:\backups\store-1   # published only if the copy verifies
```

Epochs, runs, attempts, campaigns and Evaluate relations use the same shape
(`epoch open`, `run propose|allocate|start-attempt|finish-attempt|finish`,
`run campaign ID`, `relation assert`). `tests/test_cli.py` drives a complete
two-iteration campaign with a failed attempt, a retry, costs, an Evaluate
relation, a graph export, and a backup restored and resumed; use it as the
reference invocation set.

`python -m cognitive_core` is equivalent. Each call prints one JSON document:
`{"ok": true, "result": ...}` on stdout, or `{"ok": false, "error": ...}` on
stderr. Exit codes: `0` ok, `2` usage, `3` domain error (a rejected command, a
missing record, bad JSON), `4` integrity (tampered ledger, corrupt artifact,
failed verification). Run `cognitive-core --help` and `<command> --help` for the
full argument lists.

## What is in a store

```
store.json        canonical manifest: store id, trust profile, formats
ledger.sqlite3    append-only command ledger (WAL, local filesystems only)
graph.sqlite3     disposable hypergraph projection; `graph rebuild` recreates it
artifacts/        content-addressed objects (sha256) and staging
```

## Verification

`pytest` runs the full suite (canonical vectors, artifact corruption and
truncation, idempotency, lifecycle and CAS, the two-process race, tamper
detection with triggers removed, graph projection replay, requirements and
epochs, separate-process CLI smoke tests, backup and restore).
`scripts/check_installed.py` exercises the real entry points, frozen epoch
and negative control in a fresh environment; run it from a non-editable
install (`--allow-editable` for local development only). CI
(`.github/workflows/experiment-platform.yml`) runs both on Linux and Windows.
