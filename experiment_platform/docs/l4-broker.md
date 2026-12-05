# Layer 4: local Git releases, recovery and restore

This is the first **compiled core -> independent evaluator -> Git integration ->
explicit authorization -> promotion -> activation -> removed-original restore**
composition. It is not a hill-climb. OpenFeature, CEGIS, search campaigns and
improver variants belong to later layers.

## Boundaries

The only supported release target is a newly created, broker-owned **local lab**.
The source repository, its main branch and remote protected branches are never
promotion targets. There is no production forge/merge-queue adapter, signature
verification, remote authority, PostgreSQL, denied-network hermeticity proof,
malicious-code containment, distributed atomic transaction, exactly-once
computation or power-loss durability claim.

The trust profile remains `single-trusted-local-process`, containment `none`.
Worktrees, subprocesses, hash chains and author-owned SQLite are not isolation.
Only numeric data executes in the already installed, identified trusted runtime.
Candidate scripts, source bundles and package-specified code never execute.
Local authorization records an explicit operator decision; it is not an
authenticated remote identity. A producer string and a passing score are not
authority.

## Supported API and CLI

`cognitive_core.broker.service.Lab` exposes the lifecycle below. All CLI calls
after `lab init` use `--store <lab>/store` before the subcommand. Every command
prints the existing structured JSON envelope and uses existing domain/integrity
exit codes.

| Operation | CLI | Result |
|---|---|---|
| Enroll separate lab and declared verification campaign | `lab init PATH --storage copy-allowed` | Stable repository identity, initial main/genesis refs, store and fixed policy |
| Compile within that store | `core compile -k compile` | L3 package ArtifactRef and real Compile provenance |
| Commit candidate | `lab candidate NAME --package REF -k candidate` | Durable source/config/reference commit, experiment branch and broker worktree |
| Import local Git objects | `lab import NAME GIT_DIR COMMIT --package REF -k import` | Quarantined, verified numeric tree with persisted source OID |
| Export raw candidate blobs | `lab export-tree NAME DESTINATION` | No Git metadata, credentials or evaluator data; exact closure hashes |
| Development evaluation | `lab evaluate NAME -k development` | Actual saved-package execution receipt, not release evidence |
| Prepare final integration | `lab prepare REQUEST NAME -k prepare` | Whole-tree integration with exact champion registry and loader |
| Spend sole confirmation | `lab confirm REQUEST -k confirmation` | Independent L2 receipt and external whole-integration evidence |
| Explicit local approval | `lab authorize REQUEST --reason TEXT -k authorize` | Full evidence-bound authorization ArtifactRef |
| Guarded promotion | `lab promote REQUEST -k promote` | Durable intent, expected-old main update plus unique receipt ref |
| Recovery | `lab reconcile PROMOTION` | Idempotent completion, pending/conflict or historical completion |
| Cancel unapplied intent | `lab abandon PROMOTION --reason TEXT -k cancel` | Abandoned history and cleared fence only when main is unchanged and no receipt exists |
| Activation and use | `lab activate PROMOTION -k activate`; `lab execute --events JSON` | Rechecked authority, evidence, epoch, routing and saved-core outputs |
| Revocation | `lab revoke --ref REF --reason TEXT -k revoke` | Command-side invalidation, including authorization/authority/package/epoch artifacts |
| Prepare rollback selection | `lab rollback PROMOTION REQUEST --reason TEXT -k rollback` | New integration/reuse evidence, **not approval**; separate authorize/promote still required |
| Export and restore | `lab backup SNAPSHOT`; `lab restore SNAPSHOT DESTINATION` | Verified Git bundle, refs, ledger prefix, CAS, metadata and rebuilt graph |
| Remove exact disposable original | `lab remove PATH --repo-id UUID` | Ownership-checked deletion of this lab only |
| Inspect authoritative state | `lab inspect` | Actual refs, pending/active selection and completion count |

L5 should use these operations, the returned **full ArtifactRefs**, request IDs and
promotion IDs. Do not write subject state, graph caches or Git refs as a shortcut.
`Lab.rollback` permits evidence reuse only for an identical whole Git tree,
installed loader, runtime/config/epoch/treatment and environment, with a fresh
actual routing execution. It preserves history and requires a separate explicit
authorization. With v1's one confirmed package, this proves safe identical-closure
reselection, not a second independently confirmed fallback. Revoked or incompatible
closures produce **no valid fallback; stop**.

## Exact tree and storage contracts

The controller fixes seven root-level allowed numeric/config/reference files.
The contender cannot modify the allowlist. Tree validation reads actual modes
from Git objects (including tree entries), rejecting symlinks, submodules,
executables, attributes, gitmodules, `.git` aliases, `git~1`, traversal,
nonportable/non-ASCII names, ADS/colons, DOS reserved names, case collisions,
trailing dots/spaces/control characters and oversized blobs. Imports have a
64 MiB object-byte ceiling and run `git fsck` in quarantine before materialization.
They copy object files only, never sender config/hooks/alternates and **never
invoke upload-pack**: a real hostile global `uploadpack.packObjectsHook=false`
counterexample exposed that transport path during refinement.

Commits are built with plumbing. Controller worktrees have no checkout content
until explicitly managed by the broker; workers receive raw `cat-file` blobs,
not checkout transformations. `.gitattributes` cannot introduce export-subst,
export-ignore or filters. Git hooks and text transformations are disabled,
injected repository/command environment variables are removed, and real host
system/global safety policies remain in effect. Bare repositories always use
`--git-dir`; `safe.bareRepository` is not weakened. Ref transactions receive
binary LF-exact stdin on Windows.

Shared Git objects, immutable CAS artifacts and filesystem CoW are separate
capabilities. Persistent lab metadata and ordinary exports explicitly require
`copy-allowed`; no writable hardlinks are used. `Lab.overlay_candidate(...)`
returns the opt-in `OverlayTree` context manager for a validated candidate.
It requires Linux, effective root and explicit mount authorization. It records
an unsupported diagnostic and never silently falls back to copying.
The backend is **OverlayFS file copy-up**, not block-level reflinks. Initial
lower-tree materialization is measured separately from private upper changes.

The dedicated CI job explicitly authorizes just this test on a disposable
Linux runner: broker-created lower/upper/work/mount directories, actual
copy-up, unchanged lower bytes, private upper bytes, no `.git`, logical and
allocated-byte measurements and guaranteed context-manager unmount. It uses
pipefail and requires both `OVERLAY_POSITIVE` and `1 passed`; a skip is not proof.
Local Windows supplies only negative capability evidence. CI artifacts carry
the genuine positive result when that job succeeds.

## Confirmation, intents and restore

The L4 lab declares its own engineering-verification campaign, compiles in that
ledger and uses the unchanged L2 v1 epoch. It does not open or consume the L3
development store. One frozen nominee and one execution proposal are permitted,
including failed/censored outcomes. The broker checks the actual reserved
RunProposed key, completed attempt and nomination record, not merely receipt
fields. Repeated tests/CI fixtures are protocol checks, not independent
scientific replications.

Evidence is external to the commit it attests, avoiding self-reference. It binds
repository identity, candidate commit/tree/base, final integration commit/tree,
registry routing, full package/runtime/config/epoch/treatment closure, independent
receipt/certificate, evaluator/dataset/environment, policy and explicit approval.
The graph is rebuilt provenance, never release authority. A projected Promote
derivation links integration, evidence, policy, authority and receipt.

The ledger transaction first reserves a unique intent with expected version and
base. The broker serializes the final revocation/fence check and the external
Git ref transaction under its command writer. Git atomically checks old main and
creates a unique durable receipt ref. Completion is a later append. A killed
process in between leaves an inspectable pending intent; reconciliation appends
one completion. Wrong receipt targets or unrelated base advancement never imply
success. Completed historical receipts survive later main advancement. Unresolved
effects fence new promotion; only an unapplied, unchanged-base intent can be
explicitly abandoned. A stale worker cannot revive an abandoned intent.

Snapshots compare the locked command-side state and real refs, copy a consistent
ledger prefix, verify all CAS bytes and include a Git bundle with receipt refs
and projection metadata. Restore verifies every component, reconstructs refs,
registry/receipts and graph, then executes saved bytes without the original lab.
To avoid supported backup/restore commands resetting v1's confirmation budget,
**operational restore refuses unconsumed or unfinished confirmation snapshots**.
Such snapshots may be retained for inspection, but are not fresh campaigns.
Terminal censored/failed snapshots keep their spent budget. Arbitrary owner-level
copying/rewriting is outside this trusted-local profile; there is no global
exposure service.

## Evidence and reproduction

`scripts/record_lab.py --output evidence/l4-installed-run.zip` must run with a
non-editable installed wheel. It drives separate installed CLI processes,
including a freshly compiled binding core, development and legal confirmation,
explicit authorization, owned-process termination after Git/before completion,
reopen/reconcile, activation, export, exact-original deletion, restore and equal
outputs/digests. It also exercises premature approval, unauthorized promotion,
second look, stale sibling, restored revocation and affected fallback rejection.

The archive contains `index.json`, raw `commands.json` (argv, stdout, stderr,
return codes and owned PID), and the full verified restore snapshot. Its evidence
is specific to its installed source/environment. CI publishes separate archives
for each OS/Python combination and an OverlayFS transcript. The outer-loop
counterexamples and changes are recorded in `evidence/l4-tdd-record.json`.
