#!/bin/sh
# Train the grid of models, skipping the ones that already have a log.
# usage: SIZES="100 300 1000" KINDS="window clip" scripts/grid.sh WORK_DIR
work=$1
for seed in 0 1 2; do
  for kind in ${KINDS:-window clip}; do
    for n in ${SIZES:-100 300 1000 3000}; do
      if [ ! -f "results/train/${kind}_n${n}_s${seed}.json" ]; then
        nice -n 10 ${PYTHON:-python} scripts/train.py \
          --kind "$kind" --n "$n" --seed "$seed" --work "$work"
      fi
    done
  done
done
