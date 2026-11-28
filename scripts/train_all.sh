#!/usr/bin/env bash
# All P6 training runs, one GPU job at a time: 3 seeds unconditional + 1 conditional.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}   # the molgen environment must be active, or set PY=/path/to/python
for s in 0 1 2; do $PY -m molgen.cli train --seed $s --epochs 2; done
$PY -m molgen.cli train --seed 0 --conditional --epochs 2
echo TRAIN_ALL_DONE
