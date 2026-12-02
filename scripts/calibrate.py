"""Risk control over random re-splits of the pool, for every scored model."""

import argparse
import json
from pathlib import Path

import numpy as np

from absentcert.analysis import resplit_study, to_jsonable
from absentcert.runs import SEEDS, TRAIN_SIZES, run_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="scores folder")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--kinds", nargs="+", default=["window", "clip"])
    parser.add_argument("--sizes", nargs="+", type=int, default=list(TRAIN_SIZES))
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args()
    labels = dict(np.load(args.work / "pool_labels.npz"))
    study = {}
    for kind in args.kinds:
        for n in args.sizes:
            for seed in SEEDS:
                name = run_name(kind, n, seed)
                path = args.work / f"scores_{name}.npz"
                if not path.exists():
                    continue
                video = np.load(path)["video"]
                study[name] = resplit_study(
                    video, labels["observable"], labels, reps=args.reps
                )
                print(name, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "conformal.json"
    path.write_text(json.dumps(to_jsonable(study), separators=(",", ":")) + "\n")
    print(path)


if __name__ == "__main__":
    main()
