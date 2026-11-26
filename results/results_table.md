### MOSES benchmark, 30,000 generated molecules per seed (3 seeds, mean ± sd)

| Model | Valid | Unique@10k | FCD/Test | SNN/Test | Frag/Test | Scaf/Test | IntDiv | Filters | Novelty |
|---|---|---|---|---|---|---|---|---|---|
| **This model (SELFIES transformer)** | 1.0000 ± 0.0000 | 0.9996 ± 0.0001 | 0.8410 ± 0.0321 | 0.5376 ± 0.0009 | 1.0000 ± 0.0000 | 0.8986 ± 0.0024 | 0.8611 ± 0.0001 | 0.9173 ± 0.0009 | 0.9325 ± 0.0020 |
| Unigram tokens (control) | 1.0000 | 0.7976 | 33.5377 | 0.1898 | 0.5405 | 0.0001 | 0.9357 | 0.4113 | 1.0000 |
| Untrained network (control) | 0.9207 | 0.3276 | 42.3146 | 0.1112 | 0.0018 | 0.0000 | 0.9670 | 0.7449 | 1.0000 |
| Train (MOSES paper) | 1.0 | 1.0 | 0.008 | 0.6419 | 1.0 | 0.9907 | 0.8567 | 1.0 | 1.0 |
| CharRNN (MOSES paper) | 0.9748 | 0.9994 | 0.0732 | 0.6015 | 0.9998 | 0.9242 | 0.8562 | 0.9943 | 0.8419 |
| VAE (MOSES paper) | 0.9767 | 0.9984 | 0.099 | 0.6257 | 0.9994 | 0.9386 | 0.8558 | 0.997 | 0.6949 |
| JTN-VAE (MOSES paper) | 1.0 | 0.9996 | 0.3954 | 0.5477 | 0.9965 | 0.8964 | 0.8551 | 0.976 | 0.9143 |
| LatentGAN (MOSES paper) | 0.8966 | 0.9968 | 0.2968 | 0.5371 | 0.9986 | 0.8867 | 0.8565 | 0.9735 | 0.9498 |

Rows marked "MOSES paper" are quoted from the benchmark's published table; those models were trained by their authors, not re-run here. Lower FCD is better; for the others, higher is better except where noted in the MOSES documentation.

Model size 6.3M parameters, 2 epochs over 1,568,816 molecules, 9 min per seed on one GPU; final validation loss 0.5768 (held-out slice of the training split).

### Is the metric code trustworthy?

Scoring a 30,000-molecule sample of the MOSES **training** split with this code reproduces the published "Train" row within 0.01 for 10 of 11 sample-size-robust metrics (outside: Scaf/Test). Full comparison: `results/metric_verification.json`.

Scaffold coverage grows with sample size, so `Scaf/Test` on a 30,000-molecule sample is not expected to reach a value computed over the whole training split. The two clean checks pass exactly: a test-split sample scores Novelty 1.0 and SNN/Test 1.0 against the test set itself, and a training sample scores Novelty 0.0.

### Property conditioning (logP quintile asked for vs logP of what came out)

Edges of the training quintiles: 1.69, 2.32, 2.78, 3.23.

| Asked for | Valid molecules | Unique | Median logP of output | 10th-90th percentile | Share inside the requested bin |
|---|---|---|---|---|---|
| quintile 1 | 4,999 | 4,999 | 2.03 | 0.61 to 3.24 | 37.4% |
| quintile 2 | 4,999 | 4,999 | 2.31 | 0.93 to 3.46 | 21.9% |
| quintile 3 | 4,999 | 4,999 | 2.45 | 1.13 to 3.57 | 19.8% |
| quintile 4 | 5,000 | 4,999 | 2.58 | 1.30 to 3.67 | 18.4% |
| quintile 5 | 4,999 | 4,997 | 2.75 | 1.49 to 3.85 | 28.3% |
| unconditional model | 30,000 | 29,974 | 2.43 | 1.02 to 3.61 | — |

logP of every generated molecule is recomputed with RDKit; the model never sees this number.
A random guess would land in the requested quintile 20% of the time.

### Is it copying the training set?

| Model | Exact training molecules in the sample | Nearest-neighbour Tanimoto to training: median | 99th percentile | Above 0.9 |
|---|---|---|---|---|
| This model (seed 0) | 6.74% | 0.534 | 0.923 | 1.15% |
| Unigram tokens (control) | 0.00% | 0.179 | 0.308 | 0.00% |
| Untrained network (control) | 0.00% | 0.100 | 0.194 | 0.00% |

The exact-copy column is checked against all 1,584,663 training molecules. The similarity columns compare 2,000 sampled molecules with a random 200,000-molecule reference (Morgan fingerprints, radius 2), so they understate similarity to the full training set.

