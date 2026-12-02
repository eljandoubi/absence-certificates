"""Score the pool with every trained model and tabulate the plain classifier."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from absentcert.analysis import (
    DURATION_LABELS,
    GAP_LABELS,
    OCCLUSION_LABELS,
    duration_bin,
    gap_bin,
    labels_of,
    occlusion_bin,
    plain_table,
    to_jsonable,
)
from absentcert.dataset import make_set
from absentcert.models import clip_logits, window_logits
from absentcert.runs import SEEDS, TRAIN_SIZES, load_net, run_name

POOL_SIZE = 4000


def composition(labels: dict) -> dict:
    """Counts that describe the pool: events, near misses, occlusion, observability."""
    happened = labels["happened"]
    absent = ~happened
    observable = labels["observable"]
    determinable = labels["determinable"]
    occluded = labels["occluded_fraction"]
    by_duration = duration_bin(labels["duration"])
    by_gap = gap_bin(labels["gap_min"])
    by_occlusion = occlusion_bin(labels["occluded_fraction"])
    return {
        "videos": len(happened),
        "events": int(happened.sum()),
        "events_by_duration": {
            name: int((happened & (by_duration == i)).sum())
            for i, name in enumerate(DURATION_LABELS)
        },
        "absent_by_gap": {
            name: int((absent & (by_gap == i)).sum())
            for i, name in enumerate(GAP_LABELS)
        },
        "videos_by_occlusion": {
            name: int((by_occlusion == i).sum())
            for i, name in enumerate(OCCLUSION_LABELS)
        },
        "share_observable": float(observable.mean()),
        "share_observable_events": float(observable[happened].mean()),
        "share_observable_absent": float(observable[absent].mean()),
        "share_determinable_absent": float(determinable[absent].mean()),
        "absent_observable_not_determinable": int(
            (absent & observable & ~determinable).sum()
        ),
        "absent_determinable_not_observable": int(
            (absent & determinable & ~observable).sum()
        ),
        "absent_determinable_not_observable_with_occluded_frame": int(
            (absent & determinable & ~observable & (occluded > 0)).sum()
        ),
        "absent_determinable_not_observable_without_occluded_frame": int(
            (absent & determinable & ~observable & (occluded == 0)).sum()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="weights folder")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--kinds", nargs="+", default=["window", "clip"])
    parser.add_argument("--sizes", nargs="+", type=int, default=list(TRAIN_SIZES))
    args = parser.parse_args()
    found = [
        (kind, n, seed)
        for kind in args.kinds
        for n in args.sizes
        for seed in SEEDS
        if (args.work / f"{run_name(kind, n, seed)}.pt").exists()
    ]
    if not found:
        sys.exit(f"no checkpoint of the requested models in {args.work}")
    torch.set_num_threads(4)
    pool = make_set("pool", POOL_SIZE)
    labels = labels_of(pool)
    np.savez(args.work / "pool_labels.npz", **labels)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pool.json").write_text(
        json.dumps(to_jsonable(composition(labels)), indent=1) + "\n"
    )
    table = {}
    for kind, n, seed in found:
        name = run_name(kind, n, seed)
        net = load_net(args.work, kind, n, seed)
        if kind == "clip":
            video = clip_logits(net, pool)
            np.savez(args.work / f"scores_{name}.npz", video=video)
        else:
            window, window_video, video = window_logits(net, pool)
            np.savez(
                args.work / f"scores_{name}.npz",
                video=video,
                window=window,
                window_video=window_video,
            )
        table[name] = plain_table(video, labels)
        print(name, round(table[name]["auc"], 4), flush=True)
    path = args.out / "plain_classifier.json"
    path.write_text(json.dumps(to_jsonable(table), separators=(",", ":")) + "\n")
    print(path)


if __name__ == "__main__":
    main()
