# L1 design: durable control, graph and requirements

Layer 1 of the cognitive-core experiment platform. It holds only what later layers consume. It does not contain an
evaluator, compiler, OpenFeature adapter, Git broker, trainer, PostgreSQL support or any external graph cluster.

Local verification: Windows 11 ARM64 with Python 3.13 and with Python 3.11.15 (the declared minimum, an emulated x86-64
build), SQLite 3.50. **Linux and Python 3.12 are verified by CI only**; nothing here infers cross-platform behaviour
from a local pass. `requires-python` is `>=3.11`, and `tests/test_supported_python.py` fails any source file that
needs newer syntax (the first CI run caught an f-string escape that only 3.12+ accepts).

## 1. Trust profile

Every store manifest, ledger genesis record and run records one supported profile:

```json
{"profile": "single-trusted-local-process", "version": 1, "containment": "none"}
```

`require_supported` rejects any other profile. Hashes, the event hash chain, SQLite triggers and `verify()` are **tamper
evidence inside a trusted process**. They are not malicious-owner security. They are also not a sandbox: a writable
directory or a Python subprocess provides no containment, and nothing in L1 suggests otherwise.

## 2. Canonical serialization (`ccj-1`)

This is a deliberately small, self-defined profile. It is **not** RFC 8785 (JCS) and does not claim to be "the" canonical
JSON; it avoids JCS's floating-point rules by forbidding floats.

| Aspect | Rule |
| --- | --- |
| Encoding | UTF-8, no BOM, no insignificant whitespace, separators `,` and `:` |
| Values | `null`, booleans, integers, strings, arrays, objects with **string** keys |
| Integers | `abs(n) <= 2^53 - 1`; larger values are rejected, never rounded |
| Floats, NaN, Infinity | **Rejected** on encode and decode (carry decimals as strings, as `ChartFit` does) |
| Object keys | sorted by Unicode code point; duplicates rejected on decode; non-string keys rejected on encode |
| Strings | lone surrogates and invalid UTF-8 rejected; escaping is minimal and fixed |
| Depth | at most 64 |
| Identity | `digest(value) = sha256(encode(value))`; `decode_canonical` additionally requires the input to *be* canonical |

Golden vectors (including the digest of each) are pinned in `tests/test_canonical.py`. Any change to these rules is a new
version string, not an edit to `ccj-1`.

## 3. Content-addressed artifacts

`ArtifactRef(digest, length, media_type, schema=None, algorithm="sha256")` is the identity of an artifact: the SHA-256, the
exact byte length, and the media/schema metadata. Layout: `artifacts/objects/sha256/<aa>/<rest>` plus `artifacts/staging/`.

* Publication is atomic: write to a unique staging file, fsync, re-verify length and digest, then `os.replace` (with a
  bounded retry for transient Windows sharing errors). A reader never sees a partial object.
* **Every read verifies** length and digest; a mismatch raises `ArtifactIntegrityError`, so corruption and truncation are
  explicit failures rather than silent bad data. `verify_all()` audits every object.
* Equal bytes under different media/schema are one object with distinct refs. A stored object that is already corrupt is
  never silently reused by `put`. The graph keys a spec-backed `Artifact` entity by the **whole ref**:
  `artifact_entity_id(ref) = artifact/<digest>/<sha256 of the canonical ref>` (projector `graph-projector/2`), so two
  schemas over the same bytes are two entities, and the `Evaluate` guard compares the full evaluator ref, not just its digest.
* `store.verify()` and `backup_store` follow references **inside** artifact documents: a `ChartFit` or `AtlasHypothesis`
  names its input artifacts in its body (`atlas.NESTED_REFS`), and each is verified too (problem code `artifact_document`).
  A backup therefore carries them and a restored store verifies.
* `put(repair=False)` checks for an existing object and then renames over the path. That window was examined: bytes are
  verified before publication and the store is content-addressed, so replacing an object with identical verified bytes is
  idempotent. The only difference is that a corrupt object appearing inside the window is overwritten with verified bytes
  rather than reported. No change was made; this is recorded as accepted, not as fixed.

## 4. The command ledger

`ledger.sqlite3` is SQLite in WAL mode with `PRAGMA synchronous = FULL`, application id `CCL1`, user version 1.

* **One writer, one transaction.** Every command runs in `BEGIN IMMEDIATE`. The event is appended and every guarded state
  change (`subject_state`, `entity_registry`, `supersession`) is written in that *same* transaction by the same `decide`
  function that `verify()` later replays. A command decision reads that authoritative state, never a graph projection.
* **Hash chain.** `genesis = digest({domain, store_id, trust_profile, canonical_version, ledger_format})`. Each event hash is
  `digest({domain, seq, event_id, stream_id, stream_sequence, kind, schema_version, producer, recorded_at, effective_at,
  caused_by, supersedes, payload_digest, command_key, request_digest, prev_hash})`, so editing any hashed field, the payload
  (through `payload_digest`) or the order breaks the chain.
* **Identity and time.** Events have a stable `event_id` (UUID), a `stream_id` with a gapless `stream_sequence`, a
  `schema_version`, `caused_by` and `supersedes` links, an optional caller `effective_at`, and a server `recorded_at`
  (microsecond UTC) that is the receipt time, not a claim about when something happened elsewhere. `recorded_at` never
  runs backwards: the append clamps it to the previous event's time if the wall clock stepped back, and `verify()` reports
  `time_order` when a log has a regression (including one whose chain was re-hashed).
* **Idempotency.** Every command takes a key. Same key and same request digest returns the original event (`replayed`);
  the same key with different content raises `IdempotencyConflict`; the first request wins and nothing is appended twice.
  The request digest covers kind, payload, `caused_by`, `supersedes`, `effective_at` **and the producer**, so a different
  producer reusing a key conflicts instead of silently replaying. Every front-end uses `DEFAULT_PRODUCER`, so the CLI,
  `ControlPlane` and `GraphPlane` retry each other's keys without a spurious conflict.
* **Compare-and-set.** Guarded subjects carry a `version`. A command states `expected_version`; a mismatch raises
  `VersionConflict` and appends nothing. Illegal transitions raise `IllegalTransition`; guard failures `GuardViolation`.
  `tests/test_race.py` runs four spawned processes against one subject and asserts exactly one accepted transition.
* **Supersession, not deletion.** A later event can supersede an earlier one; both stay in the log and queries choose how to
  read it (section 6).
* **Tamper evidence.** Triggers reject casual edits, but `verify()` does not rely on them: it recomputes the chain, payload
  digests, request digests, subject state and registry by replay, and `tests/test_ledger.py` drops every trigger and then
  detects isolated edits, reordering and deletion in the middle. It also checks the schema SQL.

What `verify()` cannot detect without something outside the store: an owner who rewrites and re-hashes the *whole* log, and
deletion of a *tail* of events together with the head row. Pin `head()` where the owner does not control it and pass it as
`expected_head` (`ledger verify --expect-head SEQ:HASH`); that closes truncation and rewrite for the pinned prefix only.

## 5. Epochs, runs, attempts, campaigns

```
epoch:    active -> superseded                 (EpochSucceeded opens n+1 and supersedes n in one event)
run:      proposed -> allocated -> running -> attempt_finished -> completed | failed | censored
              \-> cancelled  \-> cancelled          ^----- start_attempt (retry, with a reason) -----'
          completed | failed | censored -> invalidated   (supersedes the finish event; the result stays recorded)
attempt:  running -> finished(outcome in completed|failed|timed_out|killed|censored, cost, optional result/failure)
```

* A **run occurrence** (`run/<uuid5(store_id, idempotency_key)>`) is separate from its **attempts** (`attempt/<run>/<n>`) and
  from the **immutable spec artifact and epoch digest** it is bound to. Proposing the same spec twice with two keys makes
  two independent runs; retrying one proposal with its key is the same run.
* Failed, timed-out, killed and censored attempts are never overwritten. A retry needs a `retry_reason`; a completed
  attempt cannot be retried. Cost is a map of non-negative integer counters, summed per run and per campaign.
* A run may only be proposed under an **active** epoch whose digest matches. Every run records the trust profile.
* **Hill-climb representation.** A campaign is just `campaign_id` plus a per-run `iteration`. `campaign(id)` returns
  `next_iteration`, each iteration's run id, state, attempt count, spec digest, epoch digest and cost, the campaign
  `total_cost`, and `attempt_outcomes` / `failed_attempts` / `censored_attempts`. So repeated iterations, retries,
  failures and costs are all queryable. L1 does not decide what to try next or whether a candidate improved: that evidence
  (an independently verified outcome) is attached by upper layers as a run `result` artifact and graph relations.
* **Restoration.** `backup_store`/`store backup`/`store restore` copy a store, verify the copy, and publish it atomically
  (section 9). The restored store has the same `store_id`, so run ids and idempotency keys carry over: a resumed campaign
  continues at `next_iteration`, and re-sending an earlier key replays rather than duplicates.

## 6. Typed temporal hypergraph

The graph is a **projection**: `graph.sqlite3` is derived from the ledger, carries a watermark (last folded seq and its
event hash) and a projector version, and is disposable. `drop()` then `rebuild()` reproduces an identical snapshot digest
(tested). `status().lag` shows how far behind the ledger it is; queries sync first unless told not to.

* **Entity**: `entity_id`, `entity_kind`, optional verified `ArtifactRef`, attributes.
* **Relation**: a hyperedge of a registered kind, with **ordered, role-labelled incidences** `(direction, role, entity_id)`.
  Direction is `in` (consumed) or `out` (produced). Two incidences binding the same entity (or equal artifact digest) are
  both kept (ordinals 0, 1, ...); multiplicity is never collapsed.
* **Role schema** (code, `graph_schema.py`): per role, direction, allowed entity kinds, min/max cardinality, and whether the
  entity must be artifact-backed. Structural checks and the relation's guard run in the appending transaction against
  authoritative state.
* **`Evaluate`** must bind `package`, `evaluator`, `evaluator_epoch`, `dataset`, `lever_snapshot`, `environment` (each
  exactly once) and at least one `output`; `seed_schedule` and `attempt` are optional. Its guard requires that the evaluator
  entity's artifact **ref** (digest, length, media type and schema) is exactly the evaluator component frozen by the named
  epoch, and that any attempt belongs to that epoch.
* **What an incidence can bind.** Only entities that are not themselves facts: `Relation` and `Assertion` ids are rejected
  as incidence targets, because they do not appear as entities in a snapshot and the incidence would dangle. An assertion
  can still be *about* a relation id (its subject).
* **`Derive`** (`parent` -> `child`) is the generic derivation relation used for provenance.
* **Null lever snapshot.** `ensure_null_lever_snapshot()` declares `lever_snapshot/null`, backed by a real canonical artifact
  (idempotent), so `Evaluate` is bindable before OpenFeature exists.
* **Assertions** attach a predicate and either an object entity or a value to a subject, with status `asserted`,
  `observed` or `hypothesis`, optional evidence artifact and `caused_by`.
* **Views.** Every query takes `as_of` (a ledger seq: the prefix), `view` and `include_superseded`. `believed` reads the
  prefix as it stood, applying only supersession recorded *by* that point. `corrected` applies *all* later supersession to
  facts in that prefix. The snapshot digest covers content plus the question asked, not the watermark, so a settled
  as-of question keeps one digest as the ledger grows.
* **Provenance.** `provenance(entity, direction)` walks `Derive`/`Evaluate` incidences up (what produced it) or down (what
  consumed it); cycle-safe, shortest distance per entity, structural relations excluded.
* **`ChartFit` / `AtlasHypothesis`** (`atlas.py`) are typed, validated documents stored as artifacts and declared as
  entities. Each carries `claim_status: "hypothesis"` and support metadata; stronger claim levels
  (`estimated_alignment` < `validated_overlap_map` < `causal_interface_equivalence`) require progressively stronger
  evidence. Nothing asserts a universal manifold, global chart validity or latent-state identity.

## 7. Requirements and scientific epochs

* **Requirements** are versioned ledger subjects (`req/<id>`). `define_requirement` takes criteria (`engineering` scope by
  default) and tests; `amend_requirement` is **additive only**: it needs `expected_version`, a recorded `trigger`
  (`engineering_defect`, `coverage_gap` or `ambiguous_criterion`), a `failing_test` with a verified evidence artifact, and a
  rationale. It cannot restate, weaken or remove an existing criterion or test. `requirement(id).at_version(n)` reads any
  earlier version. A criterion in `scientific` scope is refused: that kind of change is not a requirement.
* **Epochs** are immutable artifacts naming the five scientific components: `spec`, `oracle`, `evaluator`, `generator`,
  `decision_rule`. `succeed_epoch` freezes a changed component set as epoch `n+1` (it must change at least one component,
  judged by component digest: a byte-identical component relabelled with new metadata is not a scientific change),
  supersedes `n` in the same event, and leaves `n`'s digest, runs and results bound exactly as they were. Old results never
  migrate to a new digest.
* The scientific-scope guard is **structural**: it enforces the data model, not intent. L1 invents no scientific results and
  does no candidate-aware evaluator rewriting.

## 8. CLI contract

`cognitive-core` (and `python -m cognitive_core`) is a thin wrapper over `ExperimentStore`; see `--help` on any command.

* One JSON document per call. Success: `{"ok": true, "result": ...}` on stdout. Failure: `{"ok": false, "error":
  {"type", "message"}}` on stderr. A verification that finds problems prints `{"ok": false, "result": <report>}` on stdout.
  A malformed command line is a failure too: `{"ok": false, "error": {"type": "UsageError", "message", "usage"}}` on stderr
  (compact, because `--pretty` is not yet parsed), exit 2. `--help` and `--version` print text and exit 0.
  A JSON option of the wrong shape (for example an allocation, cost or attributes that is not an object) is an
  `InvalidPayload` domain error that appends nothing, never a traceback.
* Exit codes: `0` ok, `2` usage, `3` domain error (rejected command, missing record, bad JSON), `4` integrity (tampered
  ledger, corrupt artifact, diverged projection, failed verification).
* `--store DIR` (or `COGNITIVE_CORE_STORE`) comes before the subcommand. Structured arguments are strict `ccj-1` JSON;
  `@path` reads a file. Writes require `-k KEY`; `-k auto` echoes a generated key, which is a retry key only if you keep it.
* `init` and `info` print the trust profile; `info` says plainly that it is not a sandbox.

## 9. Backup and restore

`backup_store(source, destination)` copies the ledger with SQLite's online backup API *first* and the artifact objects
*second* (so every artifact the snapshot references exists), builds in a sibling staging directory, **deep-verifies the
staged copy as a store**, drops the derived graph, and publishes it with one rename. A copy that fails verification never
appears at the destination. Restore is the same operation. It verifies the copy; it does **not** authenticate the source.
A store written with an extended graph schema or extra event kinds must be backed up with the same
`backup_store(source, destination, schema=..., registry=...)`: the staged copy is replayed against exactly those, and the
default would reject the extension's kinds. The CLI uses the default schema only, so it cannot back up such a store.

## 10. Interfaces L2 and later layers consume

| Need | Interface |
| --- | --- |
| Open/create a store | `ExperimentStore.init/open(root, schema=None, registry=None)`; `.plane`, `.graph`, `.artifacts`, `.ledger`, `.verify()` |
| Freeze an evaluator epoch | `plane.open_epoch(lineage, components, authorized_by=, idempotency_key=)`; `plane.succeed_epoch(...)` |
| Run lifecycle | `plane.propose_run/allocate_run/start_attempt/finish_attempt/finish_run/cancel_run/invalidate_run`; reads `run`, `runs`, `attempts`, `campaign` |
| Bind an evaluation | `graph.declare_entity(...)` for each input, then `graph.assert_relation(id, "Evaluate", incidences, ...)` |
| Before OpenFeature | `graph.ensure_null_lever_snapshot()` |
| Query | `graph.snapshot / entity / relation / find_relations / assertions / provenance` with `as_of`, `view`, `include_superseded` |
| Extend the schema | `GraphSchema.default().with_relation(RelationSpec(kind, roles, guard))`, passed to `init`/`open` (the same schema for the same history) |
| Add an event kind | `KindRegistry`/`EventKind` (validate, stream, decide, refs); see `tests/toy_kinds.py` |
| Restore | `backup_store(source, destination, schema=None, registry=None)`, `cognitive-core store backup/restore` |
| Name a spec artifact in the graph | `artifact_entity_id(ref)` (from `projection`); keyed by the full ref |

Library calls raise subclasses of `CognitiveCoreError` (`errors.py`); the CLI maps them to the exit codes above.

## 11. Intentional limitations

* Owner rewrite of the whole log, or deletion of a tail, is undetectable without an externally held `expected_head`.
* WAL assumes a local filesystem; network filesystems are unsupported. Directory fsync is skipped on Windows.
* The relation schema is code: `digest` covers kinds, roles and guard *names*, so a mismatched schema is detectable but a
  changed guard body is not. It is not recorded in the manifest.
* `declare_atlas` validates a chart's support at declaration time; that check is not re-verified on replay.
* No atlas composition, no derived `Artifact` entities outside the projector, and assertions cannot target `artifact/*`.
  A JSON `null` cannot be an assertion value.
* Requirements live in the ledger only (not as graph entities).
* A successor epoch's document is checked by `store.verify`, not by the ledger guard.
* The CLI opens stores with the default schema and registry: a store extended through the library cannot be verified or
  backed up from the CLI, only through the library with the same extension.
* `-k auto` keys are not retry-safe unless the caller records the echoed key.
* After a failed command an orphan artifact may remain (content-addressed, harmless).
* Not a sandbox, no network exposure, no multi-user access control, one trusted local process at a time per writer.
