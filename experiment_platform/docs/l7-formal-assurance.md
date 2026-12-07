# L7: executable scoped assurance

This layer checks **the actual L5/L6 1682-parameter, 64-logical-state-bit subject**,
not a new core. It neither promotes a release nor starts a scientific campaign.
Frozen L1-L5 sources are unchanged. Evidence is inspection-only and cannot reset
budgets, reopen confirmation, or confer live promotion authority.

## Reproduce

Python >=3.11, rustup, and either Windows ARM64 or Linux x86-64 are required.
The setup script reads the committed tool manifest, checks the official release
ZIP hash before extraction, and installs Rust **1.100.0** into the explicitly
chosen cache. It changes neither global PATH nor global Rust configuration.
The verifier is **Verus 0.2026.11.29.f823b28**, the Rust tool used by
[PDD Kit](https://githubnext.com/projects/pdd-kit/).

From `experiment_platform` on PowerShell (choose fresh output paths):

```powershell
python -m venv .formal-env
.\.formal-env\Scripts\python.exe -m pip install ".[formal]"
python scripts\setup_formal.py --tools .formal-tools
$env:RUSTUP_HOME=(Resolve-Path .formal-tools).Path + '\rustup'
$env:CARGO_HOME=(Resolve-Path .formal-tools).Path + '\cargo'
.\.formal-env\Scripts\python.exe scripts\check_formal_installed.py `
  --verus .formal-tools\verus-arm64-win\verus.exe `
  --archive .formal-tools\verus-0.2026.11.29.f823b28-arm64-win.zip `
  --output l7-installed.zip
```

On Linux use the same script with the x86-linux paths and export the two
cache variables. The CI job is a complete example. Setup and proof commands
are bounded; proof calls run sequentially with **one verifier thread**, a
90-second wall-clock limit per obligation and an SMT resource limit.

The installed console entrypoint is `cognitive-core-formal` (equivalently
`python -m cognitive_core.formal.cli`). `check` requires both `--verus` and its
`--archive`, verifies every installed Verus/vstd/Z3 member against the pinned ZIP,
and runs every gate. `inspect` checks receipt integrity and current source/
assumption identities but returns **ARCHIVED_ONLY**, never fresh proof authority.
No tool, timeout, unsupported result, parse error, partial verification, missing
negative control, or changed identity can become a passing receipt.

## Checked obligations and boundaries

| Obligation | Exact scope |
|---|---|
| Saved core step and stream induction | All 2^64 Boolean states and all 4*9*9 framed event classes; equality of all three outputs and all 64 feedback bits to independent relation equations; every finite stream by decreasing induction. UNKNOWN is the last code per field. |
| Lowered gates | Counting true operands, ALL and saturated ANY integer identities and fan-in <=128 integer magnitude bounds; unary NONE is NOT, COPY is identity. |
| Capacity | For finite sets and a deterministic encoder/decoder, recoverable messages <= codes. If there are 2^r messages and <=2^(b*k+bypass) codes, exact recovery requires r<=b*k+bypass. Same-code distinct messages cannot both be recovered. |
| Actual two-hop task state | For any finite n-node universe, exact deterministic add/remove/length-two-query stream semantics with no uncounted mutable information path require >=n^2 state bits (64 when n=8). Reachability, the common distinguishing suffix, 2^(n^2) relation cardinality and the complete stream-to-state-capacity composition are machine-checked. This is not a floating-parameter lower bound. |
| Finite error | Nonnegative integer error units and delta, rational L=p/d with p>=0,d>=1, and **every** local recurrence inequality. The proved result is d^T e_T<=N_T, with N_0=e_0 and N_(t+1)=p N_t+delta d^(t+1). This is the denominator-cleared geometric-sum envelope, not an infinite-time stability claim. |
| Decision | Integer complete-logit pairwise errors <=beta and reference gap strictly >2beta preserve that reference winner. Apply to every rival. Reference correctness is a separate premise. |
| Dual pairing | A square 2D signed permutation and positive rational scale p/q preserve the pairing with reciprocal covector scale q/p. This is a coordinate change, not independently trained model equivalence. |

The generated Boolean proof reads the pinned saved IR and is compared by Verus
to separately written update/two-hop equations. A second recursive proof composes
the exact **state and output trace**, not just independent per-step answers.
Boolean types and a 64-element next state establish the next step's precondition.
The proof accepts every valid event; it is not safety by refusal. It includes
unknown-code no-ops. Fresh all-false state defines mathematical reset.

The task-specific state lower bound is a Myhill-Nerode argument, not an inference
from sample tests. For differing edge (i,j), the common suffix removes all other
edges. If i!=j it adds j->i and queries i->i. For a self-edge and another node t,
it adds i->t and queries i->t; for a singleton node it queries the self-edge
directly. In every case the exact length-two answer reveals the selected edge.
All relation states are reachable by adds. The proof constructs the finite
Cartesian edge universe and its power set and checks their cardinalities. It
then derives an injective encoding from **full stream correctness from reset**,
using prefix/suffix composition of both the reference and an arbitrary
deterministic state transition. It does not assume an injective encoding or a
bit-recovery oracle. The application premise that the real machine's counted S
includes every mutable information path is **UNKNOWN**, not established by
the existing 64-logical-bit field declaration.

The saved tensor is independently re-certified by the existing Python translation
validator against exact IR and certificate hashes. Actual subject: 575 affine
rows, 1107 edge weights, 1682 stored parameters, 14051 tensor bytes, 661 physical
activation slots, 256 recurrent storage bytes (64 binary-valued float32 slots).
These storage numbers are not interchangeable with semantic capacity.

**There is no machine-checked Python/NumPy/IEEE refinement theorem.** The trusted
transcription, tensor validator and numeric bridge are explicitly separate.
Both installed runtime engines execute success, delete, malformed-input,
unknown-token and double fresh-reset witnesses; the receipt marks this
correspondence **EMPIRICAL**. Scalar accumulation is Python binary64 stored in
float32; vector accumulation is NumPy float32. The integer-exact argument requires
representable terms and an absolute-sum bound including bias <=2^24; the actual
certificate's bound is 9. The counterexample (2^24,1,-2^24,-1) shows why a small
final integer sum alone is insufficient for order-independent rounding.

Trust includes Verus, bundled Z3, pinned preverified vstd/builtin axioms, Rust,
OS/hardware and Python/process/hash wrappers. Local proof sources contain no
`assume`, `admit`, `external_body` or added axiom. Hashes detect drift, not a
malicious local operator forging an entire receipt. This is not a sandbox.

## Evolving limitations, not extrapolated capability

The packaged `formal/registry.json` is the versioned claim/limitations registry.
Each claim separately records **theorem status**, **application-premise status**
and **runtime-correspondence status**. A run binds it, every installed package
source, the saved IR/tensor/package/certificate, proof sources, tool archive and
actual command transcripts. Any source/assumption drift invalidates reuse;
UNKNOWN limitations remain present rather than disappearing in a new epoch.

The exact rational examples retain:

- PCA energy retention 1000000/1000001 with optimal projected task accuracy 1/2
  on four uniform points. Reconstruction is not task correctness.
- Wrong activation scaling of covectors, hidden-memory bypass, a valid kernel
  collision, and two orthogonal completions agreeing on anchors but not off-span.
- Rank-one scalar injection of all 256 one-hot byte inputs: rank alone cannot
  lower-bound arbitrary decoding on finite domains. The scalar still needs 8 bits.
- Jacobian cancellation (mean zero, second moment one), and a wrong-transition
  Lipschitz example: student Fhat(z)=2z+1 has error 7 after three steps, not 3.

Application of the recurrence needs a valid relation e=||z-T(h)||, uniform defect
||F_student(T(h),u)-T(F_teacher(h,u))||<=delta and the **student** Lipschitz bound
over the whole error tube. Spectral radius is not an operator norm. Sampled
L/delta/beta or teacher forcing cannot mark the application proved.

General real matrix projection/rank/spectral tails, reduced-rank regression,
population generalization and nonlinear J-lens transfer remain **UNKNOWN** here,
not "library-backed." Same-sample regression residual can vanish for unrelated
centered X/Y when rank(X)=samples-1; it is not an out-of-sample guarantee.
Context-sensitive task geometry uses E[G^T G], not E[G]^T E[G]; Taylor, context
and normalization errors remain separate. Tall maps have unidentified covector
components and wide maps lose kernel pairings.

[Plato's activation map](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
uses spread ratio ||X_B||F/||X_A||F, not least-squares scaling; its compressed
experiment uses top-k PCs per model and restores recipient omissions to their
training mean. The [J-space covectors](https://arxiv.org/html/2611.33304v1)
use an averaged downstream Jacobian. These are research context, not measured
or proven cross-model results in this layer.

No universal minimum core, new accuracy/parameter improvement, 100M feasibility
or SOTA is claimed. n<=8, labels/fan-in<=128 and state bits<=256 are implementation
limits, not universal lower bounds. L7 did not run a Vally campaign. Its
recorded SAML denial was specific to the attempted access path, **not** a
requirement of public `microsoft/vally`. [L8](l8-threshold.md) uses the public
0.21.0 CLI without SSO, an LLM judge, training, or paid model calls.

## Evidence

The installed check executes three positive proof files (20 foundation,
three saved-core, and 35 relation checks; the relation file rechecks the shared
foundation) and seven deliberately false files: unsaturated OR, overstrong
collision recovery, underestimated recurrence, non-strict margin, wrong dual
scale, corrupted feedback and a distinguishing suffix that incorrectly deletes
the selected edge too. Each false file must fail on its intended verification
obligation after the corresponding positive file verifies, not on parsing or
tool availability. The archive also records installed malformed/stale/misbound
receipt checks, missing-tool rejection and fresh-process archive reopening.

`evidence/l7-installed-run.zip` is a durable receipt archive: exact checked
proof sources, source closure, dependency/tool pins, raw stdout/stderr/exit codes,
claim registry and component examples. It excludes tool binaries and secrets.
The appendix record `evidence/l7-tdd-record.json` records actual incremental
red-green development. CI reruns the installed path on Linux; the checked-in
archive records the Windows ARM64 path.
