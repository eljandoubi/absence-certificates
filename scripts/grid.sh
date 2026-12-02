#!/bin/sh
# Train the grid of models into WORK_DIR, skipping a model whose checkpoint is there.
# usage: SIZES="100 300 1000" KINDS="window clip" scripts/grid.sh WORK_DIR
# FORCE=1 trains every model again.
set -e
work=${1:?usage: scripts/grid.sh WORK_DIR}
for seed in 0 1 2; do
  for kind in ${KINDS:-window clip}; do
    for n in ${SIZES:-100 300 1000 3000}; do
      checkpoint="$work/${kind}_n${n}_s${seed}.pt"
      if [ -z "$FORCE" ] && [ -s "$checkpoint" ]; then
        continue
      fi
      nice -n 10 "${PYTHON:-python}" scripts/train.py \
        --kind "$kind" --n "$n" --seed "$seed" --work "$work"
      if [ ! -s "$checkpoint" ]; then
        echo "training left no checkpoint at $checkpoint" >&2
        exit 1
      fi
    done
  done
done
