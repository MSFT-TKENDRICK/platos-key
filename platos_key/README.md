# H04: width and factual-key transfer

`reproduction/` preserves the independent geography pilot from local Git
commit `0e7008d`, including its original README, runnable scripts, tests and
hash-linked raw outputs. Run its commands from that directory. The pilot is
historical evidence, not a second run of H04.

The [preregistration](../evidence/h04-prereg.json) fixes the new study before
measurement. H04 studies a bottleneck in a map between frozen model
activations; it does not shrink or train either model.

## Reproduce H04

From the repository root, use the CPU libraries listed in
`reproduction/requirements.txt`. Models are public; use the revisions in
the preregistration. Set `OPENBLAS_NUM_THREADS=2` and `OMP_NUM_THREADS=2`.
Choose a fresh `RAW` directory outside the repository. Each stage is
restartable from its named predecessors; `seal` requires every raw file.

```powershell
python -m platos_key.measure $RAW facts qwen smol qwen-smol pythia pythia-smol seal
python -m platos_key.archive $RAW evidence\h04-raw.zip
python -m platos_key.audit evidence\h04-raw.zip evidence
python -m unittest discover -s platos_key -p 'test_*.py' -v
```

In the raw archive `*.npy` contains float32 residual-stream keys (zero
placeholders for excluded rows, never fitted); individual model JSON
records eligibility, expected token IDs and teacher-forced argmax IDs.
Pair JSON binds train/validation/test row IDs, anchors, swap targets,
per-width squared errors, centered energies, cosines, and all intervention
argmax IDs. Hit means equality of the *entire* target sequence. Tokens
after a mismatch are conditional on the true preceding answer tokens,
not free-running text. Cosine of a zero vector is recorded as zero.
`manifest.json` binds each input/output member, runtime and thread count.
The [bounds](BOUNDS.md) distinguish a necessary width from a sufficient
conditional error envelope and from empirical results.

## Vally replay

The corpus is generated from hash-checked model evidence, not synthetic
surrogates. One stimulus represents one `(pair, reduction, d)`. The executor
recomputes metrics from individual token predictions and row energies and
predicts residual using only the four fit widths. Grading compares the
claims to separately computed archive metrics, checks the fit-width receipt,
and collects custom metrics. Candidate families `rank` and `tail` compete
under the preregistered selection rule; `underreport` must fail for the
specific residual discrepancy. The CLI's pass-rate winner is not a law verdict.
The process plugin derives from the coordinator-supplied deterministic
template (ZIP SHA-256 `8b8d062eedf13ae7cd6b29703fb4fea3db0ca18f982322c753e23911bda16f1b`).
Public [Vally](https://microsoft.github.io/vally/) requires no SSO or LLM for this experiment.

```powershell
python -m platos_key.vally.prepare evidence\h04-raw.zip
Push-Location platos_key\vally
npm ci --ignore-scripts
$v = '.\node_modules\.bin\vally.cmd'
& $v lint -e eval.yaml
& $v oracle --eval-spec eval.yaml
& $v oracle --eval-spec eval.yaml --no-golden-input
& $v experiment run experiment.yaml --executor-plugin ./process-executor
Pop-Location
python -m platos_key.vally.compare $RUN_DIRECTORY evidence\h04-vally-verdict.json
```
