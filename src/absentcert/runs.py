"""Names, step budgets and checkpoint loading shared by the scripts."""

from pathlib import Path

import torch

from .models import SpaceTimeNet

STEPS = {100: 600, 300: 900, 1000: 1500, 3000: 2000}
SEEDS = (0, 1, 2)
TRAIN_SIZES = (100, 300, 1000, 3000)


def run_name(kind: str, n: int, seed: int) -> str:
    """File stem of a model: kind (clip or window), labelled videos, seed."""
    return f"{kind}_n{n}_s{seed}"


def load_net(work: Path, kind: str, n: int, seed: int) -> SpaceTimeNet:
    """Weights saved by scripts/train.py, in evaluation mode."""
    net = SpaceTimeNet()
    path = work / f"{run_name(kind, n, seed)}.pt"
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()
