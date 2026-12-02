"""Training of the clip classifier and of the window detector."""

import numpy as np
import torch
from torch import nn

from .dataset import VideoSet, cut_windows, window_table
from .models import SpaceTimeNet, to_tensor


class WindowSampler:
    """Class-balanced window batches: positives by video, negatives uniformly."""

    def __init__(self, labels: np.ndarray, video_idx: np.ndarray):
        self.pos = np.flatnonzero(labels)
        self.neg = np.flatnonzero(~labels)
        _, self.first, self.count = np.unique(
            video_idx[self.pos], return_index=True, return_counts=True
        )

    def draw(self, rng: np.random.Generator, batch: int) -> np.ndarray:
        half = batch // 2
        video = rng.integers(0, len(self.first), size=half)
        within = (rng.random(half) * self.count[video]).astype(int)
        pos = self.pos[self.first[video] + within]
        neg = self.neg[rng.integers(0, len(self.neg), size=batch - half)]
        return np.concatenate([pos, neg])


def _optimiser(net: nn.Module, steps: int, lr: float):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.05 * lr)
    return opt, sched


def _update(net, opt, sched, x, y) -> float:
    loss = nn.functional.binary_cross_entropy_with_logits(net(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    return loss.item()


def training_windows(videos: VideoSet, n_labelled: int | None = None):
    """Windows with labels; videos from index n_labelled on count as all negative."""
    video_idx, starts, labels = window_table(videos)
    if n_labelled is not None:
        labels = labels & (video_idx < n_labelled)
    return video_idx, starts, labels


def train_window_detector(
    videos: VideoSet,
    steps: int,
    seed: int,
    n_labelled: int | None = None,
    batch: int = 32,
    lr: float = 2e-3,
):
    """Detector on windows; videos from index n_labelled on are all negative."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    video_idx, starts, labels = training_windows(videos, n_labelled)
    sampler = WindowSampler(labels, video_idx)
    net = SpaceTimeNet()
    opt, sched = _optimiser(net, steps, lr)
    net.train()
    losses = []
    for _ in range(steps):
        pick = sampler.draw(rng, batch)
        x = to_tensor(cut_windows(videos, video_idx[pick], starts[pick]))
        y = torch.from_numpy(labels[pick].astype(np.float32))
        losses.append(_update(net, opt, sched, x, y))
    return net, losses


def train_clip_classifier(
    videos: VideoSet, steps: int, seed: int, batch: int = 16, lr: float = 2e-3
):
    """Classifier on whole clips with one label per video; batches share a length."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    by_length = {
        int(t): np.flatnonzero(videos.length == t) for t in np.unique(videos.length)
    }
    lengths = list(by_length)
    weights = np.array([len(by_length[t]) for t in lengths], dtype=float)
    weights /= weights.sum()
    net = SpaceTimeNet()
    opt, sched = _optimiser(net, steps, lr)
    net.train()
    losses = []
    for _ in range(steps):
        t = lengths[rng.choice(len(lengths), p=weights)]
        group = by_length[t]
        events = group[videos.happened[group]]
        absent = group[~videos.happened[group]]
        half = batch // 2
        pick = np.concatenate(
            [
                rng.choice(events if len(events) else group, half),
                rng.choice(absent if len(absent) else group, batch - half),
            ]
        )
        x = to_tensor(videos.frames[pick, :t])
        y = torch.from_numpy(videos.happened[pick].astype(np.float32))
        losses.append(_update(net, opt, sched, x, y))
    return net, losses
