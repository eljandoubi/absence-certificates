"""Train one clip classifier or window detector on N labelled videos."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from absentcert.dataset import make_set
from absentcert.models import count_parameters
from absentcert.runs import STEPS, run_name
from absentcert.training import train_clip_classifier, train_window_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["clip", "window"], required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--work", type=Path, required=True, help="weights folder")
    parser.add_argument("--out", type=Path, default=Path("results/train"))
    args = parser.parse_args()
    steps = args.steps or STEPS[args.n]
    torch.set_num_threads(4)
    videos = make_set(f"train{args.seed}", args.n)
    started = time.time()
    train = train_window_detector if args.kind == "window" else train_clip_classifier
    net, losses = train(videos, steps, args.seed)
    seconds = time.time() - started
    name = run_name(args.kind, args.n, args.seed)
    args.work.mkdir(parents=True, exist_ok=True)
    checkpoint = args.work / f"{name}.pt"
    # saved under another name first: a stopped run leaves no half-written checkpoint
    partial = checkpoint.with_name(f"{checkpoint.name}.partial")
    torch.save(net.state_dict(), partial)
    partial.replace(checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    log = {
        "kind": args.kind,
        "n": args.n,
        "seed": args.seed,
        "steps": steps,
        "parameters": count_parameters(net),
        "events": int(videos.happened.sum()),
        "loss_first_50": float(np.mean(losses[:50])),
        "loss_last_50": float(np.mean(losses[-50:])),
        "seconds": round(seconds, 1),
        "load_average": round(os.getloadavg()[0], 1),
    }
    path = args.out / f"{name}.json"
    path.write_text(json.dumps(log, indent=2) + "\n")
    print(path, log["seconds"], "s", log["loss_last_50"])


if __name__ == "__main__":
    main()
