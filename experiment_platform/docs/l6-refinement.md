# L6 local cost-only refinement authority

L6 adds `cognitive_core.refine` as a parallel, versioned authority over a
completed v1 root. It does not change the L1-L5 loader, evaluator, compiler,
broker, campaign or lever source. Adoption requires the exact completed v1
promotion, current main and receipt, prepared integration, historical evidence,
root package and original root IR. Adoption consumes no new confirmation. The
explicit local opt-in is a new authority; the L4 engineering grant does not
authorize arbitrary refinement.

## Acceptance boundary

A release must preserve the original root's complete equivalence proof over the
declared framed binary-state/input domain, remain within the immutable original
envelope (at most 9 numeric layers and 5 IR stages), and strictly improve the
lexicographic objective:

1. `stored_parameters`
2. `affine_rows`
3. `edge_weights`

The comparator is the exact current release and the equivalence reference is
always the original root. A lower parameter count is not an inference-time
claim. Evidence separately records weights, numeric package closure, and
registry/trusted-loader bytes. Search superiority, complete cost advantage,
behavioral novelty and generalization are not authorized claims.

## Proposal interface for future controllers

Producers are deliberately outside the trusted v2 verifier/loader source set.
A controller can submit the immutable `refine.proposal/1` document to
`Refinery.import_proposal`:

```json
{
  "schema": "refine.proposal/1",
  "root_ir": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "numeric.coreir/1"},
  "comparator": {
    "release": "release-id",
    "ir": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "numeric.coreir/1"}
  },
  "package": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "numeric.package/1"},
  "proof": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."},
  "campaign": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."},
  "source": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."},
  "config": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."},
  "attempt": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."},
  "provenance": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."},
  "receipt": {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."},
  "outputs": [
    {"algorithm": "sha256", "digest": "...", "length": 0, "media_type": "...", "schema": "..."}
  ]
}
```

Every reference is an immutable artifact identity. The contract binds the
controller's attempt, source/configuration, compiled package and outputs,
provenance, proof, root and exact comparator; it does not trust a producer name
or a producer's `equivalent` flag. L6 verifies the saved numeric package and
weights through the unchanged compiler correspondence, replays the development
run/attempt/NullLeverSnapshot bindings, and recomputes complete equivalence
against the original root. A supplied proof must match recomputation exactly.
Promotion validity is separate from evidence of search efficiency or total
campaign cost.

`Refinery.import_l5_archive(path)` is the frozen L5 adapter. It reads a finished
two-table campaign journal without opening or resuming a Campaign, verifies its
event chain and terminal state, selects the one frozen nominee, and validates
the exact restored-confirmed-L4 baseline, source/environment, package,
development receipt and attempt. It refuses incompatible historical
environments rather than rewriting their identity or receipt.

### Creating new evidence after adoption

After adoption every ledger event must already be recorded in the external
authority anchor, so frozen `compiled.package.build` and `measure` calls made
directly on the store leave unanchored `EntityDeclared`/`RelationAsserted`/
`RunProposed` events. The next `Refinery.open` then fails closed with
`unanchored ledger event ...`. This is intentional: v2 never catches up,
re-prefixes or injects unanchored events. Future controllers instead use:

```python
with Refinery.open(root, anchors=anchors) as refinery:
    basis = refinery.proposal_basis()       # pinned root IR + exact current comparator
    with refinery.evidence_session() as session:
        package = build(session, ir, CONFIG, key=occurrence, regime="supplied-coreir")
    with refinery.evidence_session() as session:
        receipt = measure(session, package, partition="development", key=occurrence)
    proposal = development_proposal(refinery.store, basis, package=package, receipt=receipt,
                                    campaign=campaign_ref, provenance={"campaign_id": "..."})
    refinery.import_proposal(proposal)      # full independent re-verification
```

`evidence_session()` yields a store whose ledger write-ahead-anchors each new
event and keeps its original frozen kind, payload, command key and producer.
Concretely, the mandatory `binding:v1:development:<digest(key)>` run key is
unchanged and has no `refine:` prefix. Only a closed set of events is admitted:

- frozen compile/evaluation entity declarations;
- `numeric/compile/*` derivations;
- `binding/evaluate/*` relations for development runs;
- `RunProposed` for keyed binding-v1 development runs;
- the four development run lifecycle events.

Confirmation, epoch, lab, refinement, lever, assertion, retraction,
cancellation and invalidation writes are refused, and causal, superseding or
effective-time links are refused. The session grants no proposal, release or
confirmation authority.

Recovery and idempotence:

- A process killed after its anchor intent but before the ledger commit is
  replayed exactly once on the next reopen.
- An idempotent rebuild or remeasure appends nothing.
- A failed append clears its pending intent.
- An interrupted development run is censored by the frozen evaluator and later
  refused by `import_proposal`.

`cognitive_core.proposers.development.development_proposal` is an untrusted
helper outside the trusted loader closure. It only assembles
`refine.proposal/1`; L6 recomputes everything. Adding
`cognitive_core.refine.evidence` changed the trusted loader closure digest, so
lineages adopted by earlier L6 builds report a source mismatch rather than
being silently rebound.

The installed proof runs this path on the restored, promoted lineage. It kills
an evidence child after its anchor intent, reopens twice (one replay), then
builds and measures a fresh `greedy_baseline` continuation from the exact
1682-parameter champion. That deterministic contender is the champion's fixed
point, so the fully validated proposal is refused only by the strict objective
(`plateau`). Cycles, generation, comparator, consumed campaign and
confirmation run stay unchanged, and execution remains identical. This shows
that the post-adoption evidence path works; it is not a new search result.

## Lifecycle and recovery

The local API is `Refinery.open(root, anchors=...)`, `adopt`, proposal import,
candidate creation/import, `prepare`, `make_evidence`, `authorize`, `promote`,
`reconcile`, `activate`, `execute`, and `revoke`. A separate
`cognitive-core-refine` entry point exposes these operations; `backup` and
`restore` require a current external anchor.

The v2 registry (`lab.registry/2`) is additive. The old v1 loader continues to
serve a historical root when authorized by v2, but its strict registry schema
rejects v2 trees. Adoption fences old v1 mutation paths. Promotion records a
replayable intent before the exact main-and-receipt Git ref transaction; the
independently retained SQLite authority anchor write-ahead-records ledger events
and recovers the ledger/anchor gap. A Git-committed/ledger-pending operation is
completed exactly once only when refs, receipts and evidence still match.

Rollback is a newly authorized, forward-only redeployment of a completed
release: it creates a new integration, receipt and release generation without
rewinding Git history or deleting prior evidence. It does not increment the
refinement-cycle count. Re-deployment requires fresh live revocation checks.
Root confirmation, epoch and oracle dependencies remain inherited dependencies;
revoking any live dependency prevents evidence use, promotion, activation or
execution.

Snapshots validate v1 and v2 ledgers, all refs, receipts, integrations, active
release and anchor. Active restore requires the exact current snapshot, original
location removal and durable anchor relocation. Stale or forked archives are
inspection-only. This is a single trusted local operator/process design, with
no malicious-owner isolation, power-loss transaction or distributed-atomicity
claim. Post-adoption legacy-owner writes are unsupported: an unanchored legacy
revocation is detected and makes v2 reopening fail closed rather than silently
discarding the revocation. An owner able to replace both the repository and
external anchor is outside the trust boundary.

### Concurrent local writers

Several `Refinery` handles on one lineage may run concurrently in one trusted
local account. Each v2 or evidence write begins its anchor intent while holding
the ledger write lock, commits, and finishes the anchor after releasing it:

- A reader reconciles optimistically: an anchor snapshot that is unchanged
  after reading the ledger tail proves no anchored writer raced the read, so a
  concurrent commit is reread instead of reported as unanchored.
- A writer whose event a peer already finished (perhaps beginning another
  intent) accepts that settlement only when its exact event lies inside the
  anchored ledger prefix (`AuthorityAnchor.finish_committed`).
- Frozen v1 candidate bookkeeping (`LabCandidateRequested`/`Committed`) is
  anchored only under the ledger lock, so it cannot interleave with an intent.
- `promote` re-reads the anchor under the ledger lock immediately before its
  Git ref transaction. An intent left by a stopped peer, whose replay guards
  read Git, fences the transaction ("reopen to reconcile"), so moving main
  cannot make that intent unreplayable.
- Evidence sessions accept only the ledger's own producer, the only producer
  the replay path can reproduce.

Foreign Git drift (a ref moved outside the v2 API) that leaves an anchored
abandonment or completion unreplayable fails closed on every later open; it
is not repaired automatically. An operator may discard only an intent whose
ledger event is absent and whose ledger head is unchanged, via
`abandon_uncommitted_anchor_write`, which runs under the ledger lock.

## Evidence copies versus live authority

CI uploads `l6-<os>-<python>` (the canonical proof report) and
`l6-raw-<os>-<python>` (`l6-raw-evidence.zip`). The raw archive contains:

- the verified final snapshot: CAS store, v1+v2 ledger, Git history bundle,
  projection and lab identity;
- an inspection-only JSON export of the anchor;
- the child-process transcript;
- the installed source and environment identities;
- a `refine.raw-evidence/1` manifest with per-file SHA-256 hashes.

The archive is an evidence copy. It cannot be actively restored on its own
because the live SQLite anchor and origin are not in it, so it cannot reset
budgets, looks, releases or revocations. Each CI lineage is disposable and is
discarded with its runner.

[`l6-installed-run.zip`](../evidence/l6-installed-run.zip) (SHA-256
`0f180f00177d88bc51452af89de5124737fd37066880ec900f7e353ecbbc668f`) is the
same kind of archive. It was recorded by the installed wheel of source tree
`133210562f943fc0d823809528940a317918280b` on Windows ARM64 CPython 3.13.17,
from lineage `091eceab60e2ee5ddef18339d6192a0a5199aa029d28518243b3b327f978cd1e`
(store `e97dbfd9-17e8-445a-a13d-32f30f89bf6a`). It records:

- one promotion, with a kill between Git and the ledger and exactly one completion;
- one consumed campaign and no new confirmation;
- a restore with identical outputs;
- a post-adoption run `ff33097f-2970-5fa9-a115-0dc2c270544c` whose contender
  plateaued;
- a final head at seq 709 equal to the live anchor.

That lineage's live anchor stays outside the repository.

Equivalence-proof digests are environment-bound: the frozen checker identity
(`equiv._identity`) includes the exact Python version and the checked-out
checker source bytes. Proofs can therefore differ between OS/Python jobs.
Each is recomputed and checked in the environment that adopts it.

## Development record

`evidence/l6-tdd-record.json` records the RED/GREEN commits, the CI outer
loops, the bounded implementation-review findings and their fixes, and the
observed but unfixed frozen-L5 Windows worker-exit timeout.
