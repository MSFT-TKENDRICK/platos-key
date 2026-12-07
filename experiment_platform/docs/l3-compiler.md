# Known-program numeric core

The deployed task fixes eight entities so **every** direct relation fits in
64 recurrent bits. One framed record advances one transition. There is no
event-count limit in the core. Feedback starts at zero in each process/episode.
This is a compiled threshold circuit with hand-constructed weights; no
pretraining, SGD, LLM, answer table, ALTA, Tracr, or Rocket/YOLO adapter.

## What executes

`compiled/ir.py` constructs a staged Boolean circuit. A wire denotes an
input token, an old state bit, or an earlier stage's output. A field supplies
one one-hot token (including UNKNOWN); its name/type/vocabulary are data.
The input code does not dispatch on operations, combine endpoint indices,
or compute validity. Within the graph, endpoint conjunction selects a pair;
the add/remove token gates set or clear only that pair. Query reads the
old state: select outgoing edges of `x`, select incoming edges of `y`,
intersect on `m`, and saturate the result to one. UNKNOWN gates acceptance
and query readout; it cannot enable a write. No derived edge is cached.

The compiler lowers `ALL`, `ANY`, `NOT`, `COPY` to sparse affine rows followed
by ReLU. The binary image has a versioned magic + ccj-1 header (token layout,
layer shapes, feedback and readout coordinates), followed by little-endian
uint32 row lengths and source indices, and binary32 edge weights and biases.
Depth and fan-in are bounded at compilation; sequences need not be padded.
The vector engine uses indexed gathers and segmented sums over the saved
edges; the scalar engine independently iterates their coordinates. The only
runtime loop outside the layers advances records, copies feedback wires,
and reads output wires. Both use a CPU; removing the *task solver*, not
removing arithmetic from the CPU, is the independence check.

`certificate.py` independently parses the image with `struct`; it does not
call the compiler or runner decoder. It checks every stage, index, shape,
coefficient, bias, field map, next-state and output coordinate against the IR,
including absence of surplus bytes. On binary operands, `ALL` is
`ReLU(sum(x)-(k-1))`, `NONE` is `ReLU(1-sum(x))`, `NOT` is unary `NONE`,
and `ANY` is `NONE(NONE(x))`. Thus every gadget boundary is binary. The
checker bounds absolute products and **all partial sums**, including bias,
by `sum(abs(w))+abs(b) <= 2^24`: integer operations are exact in fp32 in any
reduction order. This does not assume preactivations lie in `[0,1]`.
Scalar Python arithmetic on the same integral operands is exact before
storing fp32. Zero-state induction gives lowering correspondence for any
finite sequence of framed records, not arbitrary real inputs, approximate
weights, or a proof that a different CoreIR solves this task.

## Execute and measure

With an initialized store, `cognitive-core core compile -k build-1` returns a
**Package ArtifactRef**. Save the `result` object as `package.json`. Run
`cognitive-core core stream --package @package.json --events @episode.json`
with an array of named `{operation,source,target}` records.
`cognitive-core core evaluate development --package @package.json -k dev-1`
executes both generic engines via L2 `evaluate_runner`; require `result.pass`.
Each L2 episode receives verified package bytes and a newly empty scanner.
The recorded cost includes artifact reads, certificate checks, both engines,
state comparison and the independent scoring loop. It is not pure inference
latency. `core stream` measures neither performance nor correctness.

For **standalone streaming**, export the package manifest and its `ir` and
`weights` refs with `cognitive-core artifact get --ref @ref.json --output PATH`.
Then pipe one named JSON record per line to
`cognitive-core-stream --ir ir.json --weights weights.bin [--engine scalar]`.
It verifies lowering and emits one integer triple immediately per record.
It imports no task, compiler, evaluator or store. The persisted state is
the compiled model, not an episode checkpoint. Starting again with just a
previously true query produces `[1,1,0]`.

The package binds compiler/driver source, runtime source, deterministic
config, IR, weights, certificate, trust, and frozen epoch/schedule. Compilation
and verification use the *stored* IR, config and weights. Only the exact
published deterministic constructor gets the `known-program` label; other
IR must be identified as `supplied-coreir`. A typed latch uses the same
source digest and adapter, without the binding evaluator. A naked model,
assertion, or metadata digest is not a recorded successful compilation.

L1's existing `Derive` represents `operation=Compile`; its ordered parents
are IR, config, compiler, runner, compile environment, and (for binding) the
epoch. Ordered children are weights, certificate and package. Reuse of the
same occurrence must match the request. The package entity is **the same
entity** as the input of L2's `Evaluate`. Verify the receipt's full refs,
including measurement adapter, dataset, evaluator/epoch, lever snapshot,
environment, attempt and output. The adapter additionally identifies the
actual NumPy version, CPU kernel binary and Python executable. This is source
and execution provenance, not a hermetic OS attestation. Running an existing
measurement key with a different environment or changed implementation is
not an identical retry. Inspect historical `run attempts` and its result ref
without calling `evaluate` again.

## Resource and evidence boundary

For this construction the measured topology for `n=2..8` has nine layers,
`9n²+5n+7` affine rows (one bias per row) and `18n²+5n+10` stored edge
weights. The construction uses a constant number of gates per ordered pair
and a linear number of middle-entity reductions: no enumeration of relations.
A looser quadratic budget on **both** parameters and image bytes rejects even
a full nine-bit state decoder, before counting its answer or update table.

| Capacity | Recurrent bits | Saved fp32 parameters | Tensor image bytes |
|---:|---:|---:|---:|
| 2 | 4 | 145 | 1,470 |
| 3 | 9 | 290 | 2,662 |
| 4 | 16 | 489 | 4,290 |
| 5 | 25 | 742 | 6,359 |
| 6 | 36 | 1,049 | 8,864 |
| 7 | 49 | 1,410 | 11,811 |
| 8 | 64 | 1,825 | 15,195 |

At eight, all 1,202 edge weights and 623 biases are nonzero: 7,300 parameter
bytes plus 7,300 sparse-layout bytes and 595 header/framing bytes. There are
709 fp32 tape slots including the 64 recurrent slots (256 bytes of live
relation state). This excludes transient gathers, Python objects and engine
allocator overhead; these are not total RSS figures. The source bundle of
the runner is 36,858 bytes, separate from the 1,733-byte package manifest,
the tensor image and external Python/NumPy runtime.

[Recorded run](../evidence/l3-compiled-run.zip) contains the actual index,
ledger events and CAS objects, including weights, certificate, source,
per-event outcomes and both hyperedges. [Decision record](../evidence/l3-tdd-record.json)
distinguishes engineering counterexamples from scientific results. To reproduce,
initialize a dedicated *development* store and run `python scripts/record_core.py
STORE NEW.zip`. Timestamps/occurrence receipts vary; inspect content refs.

This is not a gain over an incumbent. The recorded candidate has **416/416
development events**, not a confirmation result. No L3 production confirmation
look was used. The existing L2 confirmation command freezes one nominee before
release and reserves one evaluation occurrence per store/epoch; copying stores,
changing keys or retrying failed nominees is not an independent trial. The local
operator is trusted, containment none, not a cryptographic holdout. L4 must bind
the exact package/evidence to Git integration, promotion and recovery. Campaign
levers, repeated genuine improvements and post-restart campaign continuation
remain L5/L6 work.
