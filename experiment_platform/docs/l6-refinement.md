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
