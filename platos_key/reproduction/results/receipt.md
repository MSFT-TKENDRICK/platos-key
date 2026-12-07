# One frozen-model pair reproduced a donor-driven answer change

Qwen2.5-0.5B's mapped key made SmolLM2-360M generate the donor answer on
**9/31 held-out swaps (29.0%)**, versus 1/31 for a shuffled fit and 1/31 for
a random rotation. The recipient's own donor-subject key worked on 21/31.
All nine mapped-key hits were also self-swap hits. For example, on *The
largest city in Germany is*, SmolLM2 ordinarily generated ` Berlin, which
is located in`; with Qwen's mapped Canada key it generated ` Toronto, which
is located in`. The prompt, recipient weights and decoding rule were unchanged.

This is a **fresh, one-direction factual-recall pilot**, not a reproduction of
Stanford's 41% median over 20 pairs. It tests access to a fact both models
already recalled, not installation of new knowledge or a universal coordinate system.

### Fixed design and denominators

The [implementation](../pilot.py) and [full protocol](../README.md#protocol-fixed-before-scoring)
specify the [original experiment](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key),
model and source-data revisions, templates, token boundaries, seed, thresholds
and tie rule. The input sample was fixed before recall was scored.

- Seven geographic relations had **1,912 source rows**: city/country 27,
  capital 24, currency 30, language 24, largest city 24, landmark/country
  836, and landmark/continent 947. Hash-sampling at most 128 per relation
  retained 385, leaving 1,527 outside the sample.
- Four of the 385 had the answer in the subject and were excluded by both
  models. The six-token budget excluded one additional donor answer and two
  recipient answers (one overlapping). No other tokenizer exclusions occurred.
  Qwen recalled **136/380** scored prompts (244 incorrect); SmolLM2 recalled
  **199/379** (180 incorrect). Across all 385, 115 were recalled by both,
  21 by Qwen only, 84 by SmolLM2 only and 165 by neither, including exclusions.
- Those 115 jointly recalled rows split into **62/22/31 rows** on **55/20/26
  disjoint subjects** (train/validation/test), clearing the predeclared minima
  of 16/6/6 subjects. One validation row had no distinct eligible same-relation
  partner; all test rows had one. There were 21 validation and 31 test swaps
  (minimum six each), 20 distinct test recipient subjects and 20 distinct donor
  answers. Currency had no eligible test row.
- A rotation and single spread ratio were fit on train only, using the last
  subject token's post-block residual. Validation hits for donor/recipient
  blocks 6/8, 6/16, 12/8 and 12/16 were **7, 6, 6 and 7** out of 21. The
  preset shallower-layer tie rule selected **6/8**, scale **9.5352**.

### Held-out actual generation

All six methods used the same donor/recipient pairs. A hit required the
canonical answer's entire token sequence at the start of greedy generation.

| Intervention | Hits/trials | Micro | Relation-macro |
|---|---:|---:|---:|
| No swap | 0/31 | 0.0% | 0.0% |
| Insert current subject's cached recipient key | 0/31 | 0.0% | 0.0% |
| Insert donor subject's own **recipient** key (self-swap) | 21/31 | 67.7% | 70.5% |
| Insert mapped **donor-model** key | 9/31 | 29.0% | 20.8% |
| Random semi-orthogonal map | 1/31 | 3.2% | 1.5% |
| Rotation fit to shuffled pairs | 1/31 | 3.2% | 1.5% |

Identity and no-swap produced the same full decoded continuations on every
pair. Mapped-key hits by relation: city/country 0/2, capital 0/4, language
1/3, largest city 1/5, landmark/country 1/6 and landmark/continent 6/11.
Without that last relation the result is 3/20. The 42.9% retention (9/21)
is relative to this pair's self-swap rate, not Stanford's cross-pair median.
One split, reused recipients, exact-prefix scoring and only one draw of each
control limit generalization; these are not 31 independent model-pair trials.

### What the data identify

The [post-hoc diagnostic](../geometry.py) used the already-selected layers,
without refitting or selecting anything. Both centered training matrices had
numerical **rank 61** (62 training rows), against widths **896 and 960**.
On the 31 jointly recalled test keys, **50.9% of donor energy and 55.7% of
recipient energy lay outside their respective training spans**, measured
about the training mean. These are ratios of summed squared norms, not means
of per-key percentages. The map's orthogonal completion on unseen directions
is underdetermined: a successful intervention is not evidence that the whole
rotation is uniquely learned.

### Replay and audit

The selected checkout initially tracked only a one-line README; there was no
default demo. This run used Windows ARM64, Python 3.13.17, Torch 2.14.1+cpu,
Transformers 5.18.0, NumPy 2.5.3, CPU float32 and four Torch threads. The
two pinned model snapshots were cached first and loaded sequentially. In
PowerShell, with the dependencies in `requirements.txt` and weights cached:

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
python -u .\pilot.py
python -u .\geometry.py
python -m unittest -v test_pilot test_receipt
```

For a cold cache, omit `HF_HUB_OFFLINE` on the first run; the pinned public
geography files are fetched separately via HTTPS. Pilot wall time was
**657.0 s**, peak process working set **2,576.3 MiB**; the donor and recipient
load-plus-baseline stages took 249.0 s and 210.1 s respectively. The separate
diagnostic took **57.7 s**, peak **2,661.4 MiB**. These measurements exclude
the initial model downloads and are not whole-system memory figures.

| Exact machine-readable output | SHA-256 of recorded bytes |
|---|---|
| [Raw facts, exclusions, split rows, layer sweep and every scored continuation](geography-pilot.json) | `8120339c4eb87cbcc298379f60ef7c3d91294eadcc0f67007141bb480c3673d8` |
| [Rank, thresholds and off-span energy](geography-geometry.json) | `f7ee16d0dcab29d323abc2766ebbd7acbed417ccf9d030bb1ffeb9604ee3bee2` |

The five method tests cover the map, rectangular scaling, subject grouping,
macro scoring and subspace energy. A sixth test verifies the linked raw-result
hash, split disjointness and paired membership, and independently rescores the
saved baseline/swap continuations. All six passed. Re-execution creates a new
receipt with new timing values and therefore a different digest.
