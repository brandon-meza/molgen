# Protocol

Committed before any training code runs. Changes after the first training run go in the change log at the end.

## Question
How good is a small transformer trained on SELFIES strings at generating drug-like molecules, measured with the
MOSES benchmark, on one consumer GPU? And does conditioning on a simple property actually move the generated
distribution, judged by an independent calculation?

## Data
- MOSES splits as shipped in the `molsets` package (MIT): `train`, `test`, `test_scaffolds`. Sizes and the
  checks that the splits do not overlap are in `results/audit.json`. No molecule file is redistributed here.
- Representation: SELFIES (every string decodes to a valid molecule by construction, so validity measures the
  decoder, not the grammar). The audit records the encode/decode round-trip rate on a training sample.
- Tokenisation: SELFIES tokens, vocabulary built from the **training split only**, plus `[pad] [bos] [eos]`.
  `max_len` is fixed from the training-token length distribution in the audit; any training molecule that does
  not fit is dropped and counted in `results/train_*.json`.

## Models
- **Main model:** decoder-only transformer over SELFIES tokens (learned positional embeddings, pre-norm,
  GELU), trained with next-token cross-entropy, padding ignored. Size, context and all hyperparameters are
  recorded in the run config and reported.
- **Conditional model:** the same architecture, trained from scratch with one extra control token in front of the
  sequence giving the quintile of the molecule's Crippen logP in the training set. Quintile edges come from the
  training split only.
- **Controls, which must score badly:**
  - *unigram*: tokens drawn independently from the training token frequencies, with lengths drawn from the
    training length distribution;
  - *untrained*: the main architecture at initialisation.

## Training
- Optimiser AdamW, cosine schedule with warm-up, bf16 autocast, gradient clipping. Fixed number of epochs,
  decided before the run; no early stopping on any test metric.
- **Model selection: validation loss on a 1% slice held out of the training split.** MOSES `test` and
  `test_scaffolds` are used only to compute final metrics, never to choose a checkpoint or a hyperparameter.
- Three seeds for the main model. Reported numbers are mean and standard deviation over seeds, as the MOSES
  table does.

## Evaluation
- Sampling: 30,000 molecules per model per seed (the number the MOSES README recommends), temperature 1.0,
  no nucleus or top-k truncation, one fixed seed per run.
- Metrics: the official `moses.metrics.get_all_metrics` (Valid, Unique@1k/@10k, FCD, SNN, Frag, Scaf against
  both `test` and `test_scaffolds`, IntDiv, IntDiv2, Filters, Novelty). `molsets` 0.3.1 needs two one-line
  compatibility shims on the current stack (`src/molgen/compat.py`); `tests/test_metrics.py` checks that the
  metric code still reproduces known MOSES values, so the shims are verified by output.
- Comparison: the published MOSES table (README of the benchmark repository) is quoted as the reference, with a
  note that those baselines were trained by their authors, not re-run here. One cheap baseline (`unigram`) is
  run locally so that the metric code is exercised on something that must fail.

## Property conditioning (the one conditioned experiment)
- Target property: Crippen logP, computed by RDKit, binned into training-set quintiles.
- Procedure: sample 5,000 molecules per requested quintile, recompute logP of each **generated** molecule with
  RDKit (an independent calculation, not the model's own score), and report the distribution per requested bin.
- Reported: median logP per requested bin, the share of samples landing in the requested bin, and the same two
  numbers for the unconditional model as the reference. Validity and uniqueness are reported per bin too, so a
  model that "obeys" by collapsing to a few molecules is visible.

## Failure analysis
- Share of samples that are invalid, duplicated inside the sample, or identical to a training molecule.
- Nearest-neighbour check: for a random subsample of generated molecules, the maximum Morgan-fingerprint
  Tanimoto similarity to the training set, reporting the share at 1.0 (an exact copy) and above 0.9.
- A small grid of generated structures is saved as an image, including the ones flagged by the MOSES filters.

## Definition of done
A clean rerun from the README commands reproduces `results/metrics.json` within the reported seed spread, and
every number in the README comes from a file in `results/`.

## Change log
- 2026-11-28, after publication, in a code review: the logP labels of the training cache were misaligned
  against their molecules. One molecule of 1,584,663 was dropped as too long, and the label array was cut at
  the tail instead of filtered with the same mask, so every row after the dropped one carried the previous
  molecule's logP (94.6% of rows; correlation 0.37 between stored and true logP on those rows). Only the
  conditional model is affected: the unconditional models never read the labels, and the molecule rows and
  the vocabulary are unchanged (checked by rebuilding the cache and comparing). Fix: `encode_all` returns the
  keep mask and the labels are filtered with it (`tests/test_molgen.py` covers the alignment). The conditional
  model was retrained and re-evaluated; `results/conditioning.json` and the README conditioning section are
  the new run, and the README states that the earlier table came from the mislabelled run.
- 2026-11-28, same review: the filter-flagged grid promised above was not produced. `figures/generated_flagged.png`
  now shows molecules the MOSES filters reject, next to the random grid.
