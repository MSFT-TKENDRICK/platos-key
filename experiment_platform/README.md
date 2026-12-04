# Cognitive-core experiment platform: layer 1

Durable control plane for the cognitive-core experiment platform. This layer
provides only what later layers consume; it contains no evaluator, compiler,
OpenFeature adapter, Git broker or trainer.

Status: layer 1 of a six-layer stack. See `docs/l1-design.md` for the exact
formats, invariants, public interfaces and intentional limitations, and
`evidence/l1-tdd-record.json` for the red/green and outer-loop decision record.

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
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\cognitive-core init C:\data\store
```

Core library uses only the Python standard library; `pytest` is a pinned
development dependency.
