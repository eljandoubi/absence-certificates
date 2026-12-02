"""A small space-time network, used on whole clips and on windows of 8 frames."""

import numpy as np
import torch
from torch import nn

from .canvas import PALETTE
from .dataset import VideoSet, cut_windows, window_table


class SpaceTimeNet(nn.Module):
    """Patchify, per-frame 3x3 convolutions, two space-time convolutions, max pool."""

    def __init__(self, width: tuple[int, int, int, int] = (12, 24, 32, 48)):
        super().__init__()
        a, b, c, d = width
        self.body = nn.Sequential(
            nn.Conv3d(3, a, (1, 2, 2), stride=(1, 2, 2)),
            nn.ReLU(),
            nn.Conv3d(a, b, (1, 3, 3), padding=(0, 1, 1)),
            nn.ReLU(),
            nn.Conv3d(b, c, 3, stride=(1, 2, 2), padding=1),
            nn.ReLU(),
            nn.Conv3d(c, d, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logit of shape (batch,) for input of shape (batch, 3, frames, H, W)."""
        return self.head(self.body(x).amax(dim=(2, 3, 4))).squeeze(-1)


def to_tensor(frames: np.ndarray) -> torch.Tensor:
    """Palette frames (batch, T, H, W) to a float tensor (batch, 3, T, H, W)."""
    rgb = torch.from_numpy(PALETTE[frames])
    return rgb.permute(0, 4, 1, 2, 3).float() / 255.0


def count_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def clip_logits(net: SpaceTimeNet, videos: VideoSet, batch: int = 64) -> np.ndarray:
    """One logit per video from the whole clip, batched by clip length."""
    net.eval()
    out = np.empty(len(videos))
    for length in np.unique(videos.length):
        index = np.flatnonzero(videos.length == length)
        for i in range(0, len(index), batch):
            part = index[i : i + batch]
            x = to_tensor(videos.frames[part, :length])
            out[part] = net(x).double().numpy()
    return out


@torch.no_grad()
def window_logits(net: SpaceTimeNet, videos: VideoSet, batch: int = 256):
    """Logit of every window, with the video index of each window and the video max."""
    net.eval()
    video_idx, starts, _ = window_table(videos)
    logits = np.empty(len(video_idx))
    for i in range(0, len(video_idx), batch):
        part = slice(i, i + batch)
        x = to_tensor(cut_windows(videos, video_idx[part], starts[part]))
        logits[part] = net(x).double().numpy()
    clip = np.full(len(videos), -np.inf)
    np.maximum.at(clip, video_idx, logits)
    return logits, video_idx, clip
