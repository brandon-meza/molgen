#!/usr/bin/env bash
# Sample and score every trained model, plus the controls. Run after scripts/train_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}   # the molgen environment must be active, or set PY=/path/to/python
N=${N:-30000}
$PY scripts/verify_metrics.py                                   # metric code vs published MOSES values
for s in 0 1 2; do $PY -m molgen.cli sample --tag uncond_seed$s --n "$N" --seed "$s"; done
for b in 0 1 2 3 4; do $PY -m molgen.cli sample --tag cond_seed0 --n 5000 --cond-bin "$b" --seed 0; done
$PY -m molgen.cli sample --tag cond_seed0 --n "$N" --cond-bin 2 --seed 100     # middle bin, full-size sample
$PY scripts/make_controls.py                                    # unigram and untrained controls
$PY -m molgen.cli metrics --tags uncond_seed0_s0 uncond_seed1_s1 uncond_seed2_s2 unigram_s0 untrained_s0
$PY scripts/conditioning.py
$PY -m molgen.cli report
echo EVAL_ALL_DONE
