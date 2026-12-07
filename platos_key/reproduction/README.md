# Plato's Key: a reduced causal-transfer experiment

Does a factual key taken from one **frozen base model** make a different model
give the donor's answer? This is an independent, single-direction pilot of
[Cheng et al.'s Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
It is **not** a rerun of the authors' 12 models, 20 pairs or 8,800 facts. The
study measures an inference-time intervention, not persistent knowledge transfer.

**Recorded result:** the donor answer appeared on 9/31 held-out mapped-key swaps,
21/31 recipient self-swaps and 1/31 under each map control.
See the [experiment receipt](results/receipt.md) for all denominators, raw
outputs and the rank diagnostic.

## Run

Use Python with the CPU packages in `requirements.txt` (the experiment records
the versions it actually runs). The pinned base checkpoints are public and
loaded one at a time; model weights are cached outside this repository.

```powershell
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '2'
python pilot.py
python geometry.py
python -m unittest -v test_pilot test_receipt
```

`results/geography-pilot.json` records eligibility, actual generated text,
split memberships (zero-based row indices into `facts`), validation scores,
held-out swaps, wall time and peak process memory. Insufficient eligible
data produces a diagnostic result, **not** a zero-accuracy result. A rerun
overwrites this file.

After a scored run, `geometry.py` re-extracts only the selected prefill layers.
`results/geography-geometry.json` binds its rank and energy diagnostics to the
raw result's SHA-256. It projects **all** jointly recalled test keys, centered
at the training mean, onto the training row span. It never uses this
diagnostic to change the layers, map, dataset or test membership.

## Protocol fixed before scoring

| Choice | Pilot |
|---|---|
| Models | Qwen2.5-0.5B donor and SmolLM2-360M recipient. Exact checkpoint SHAs and dataset revision in `pilot.py`. CPU float32, four Torch threads, no weight updates. |
| Data | Seven geography relations from the [MIT-licensed LRE dataset](https://github.com/evandez/relations/tree/1b9ec3cf2b8368e42bde7e80fcef384312a6ec07/data/factual). One fixed template per relation, up to 128 samples per relation by seeded hash, exclude answer-in-subject rows. |
| Recall | Both models must greedily generate the **entire answer's canonical token sequence** as a prefix in at most six new tokens. Case, spelling and tokenization matter; aliases are not accepted. |
| Intervention | Find the last subject token by offsets in each tokenizer. Capture the raw decoder block output there and replace only that vector in the recipient's prefill; all subsequent generation is the recipient's. Reject ambiguous endpoint tokenization, first-token subjects and subjects at the prompt end. |
| Fit | Center paired training keys. With observations as rows, `U, _, Vt = svd(B.T @ A)` and `R = U @ Vt`. Apply `mean_B + (z - mean_A) @ R.T * (norm(B) / norm(A))` using centered **unprojected** Frobenius norms. The map can be rectangular and include reflections. |
| Split and selection | Group all jointly recalled rows by normalized subject; seed 42, 55% train, 20% validation, remainder test (rounded at cumulative cutoffs). Require 16/6/6 distinct subjects respectively and at least six validation and six test swaps. Try donor blocks 6/12 and recipient blocks 8/16 (one-based); select highest validation transfer count, ties favor shallower donor then recipient. |
| Readout | For each eligible donor fact, one same-relation recipient with a different subject and non-overlapping answer prefix. Candidates must be encodable by the target tokenizer. Each method uses identical held-out swaps. Report hits, denominators, micro accuracy and equal-weight macro accuracy across represented test relations. |
| Controls | Unmodified recipient; identity patch (recipient's key for its **current** subject); self-swap (recipient's key for the **donor's** subject); unrelated random semi-orthogonal map; rotation fitted after shuffling recipient training keys. Both map controls use the same means and spread ratio. |

This design can show a donor-driven answer change on jointly known facts. It
does not test recovery of unknown facts, composition across three models,
principal-component compression, SAE features or a distilled model. With fewer
training rows than hidden dimensions, the rotation is underdetermined off the
training subspace. Repeated answers and repeated recipient subjects also mean
that swaps should not be treated as independent measurements.