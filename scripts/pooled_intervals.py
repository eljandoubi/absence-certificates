"""Miss rates pooled over the seeds, with intervals that resample whole events."""

import argparse
import json
from pathlib import Path

import numpy as np

from absentcert.analysis import pooled_false_absence, to_jsonable
from absentcert.runs import SEEDS, run_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="scores folder")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--n", type=int, default=1000, help="labelled videos")
    parser.add_argument("--kinds", nargs="+", default=["clip", "window"])
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    labels = dict(np.load(args.work / "pool_labels.npz"))
    rng = np.random.default_rng(0)
    study = {"n": args.n, "reps": args.reps}
    for kind in args.kinds:
        names = [run_name(kind, args.n, seed) for seed in SEEDS]
        logits = np.stack(
            [np.load(args.work / f"scores_{name}.npz")["video"] for name in names]
        )
        study[kind] = pooled_false_absence(logits, labels, rng, args.reps)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "pooled_intervals.json"
    path.write_text(json.dumps(to_jsonable(study), indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
