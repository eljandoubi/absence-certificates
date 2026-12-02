"""Pixel gap between the two sprites and straight motion with wall bounce."""

import numpy as np

from .canvas import BLUE_MASK, RED_MASK, H

OFFSET = H - 1


def _pixel_offsets(mask: np.ndarray) -> np.ndarray:
    """Row and column offsets from the centre of every True pixel of a mask."""
    half = mask.shape[0] // 2
    rows, cols = np.nonzero(mask)
    return np.stack([rows - half, cols - half], axis=1)


def _build_gap_table() -> np.ndarray:
    """Gap for every offset of the blue centre from the red centre, from the masks."""
    red = _pixel_offsets(RED_MASK).astype(np.int16)
    blue = _pixel_offsets(BLUE_MASK).astype(np.int16)
    d = np.arange(-OFFSET, OFFSET + 1)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    shift = np.stack([dy.ravel(), dx.ravel()], axis=1).astype(np.int16)
    blue_at = blue[None, :, :] + shift[:, None, :]
    diff = np.abs(red[None, :, None, :] - blue_at[:, None, :, :])
    distance = diff.max(axis=3).min(axis=(1, 2))
    return (distance - 1).reshape(d.size, d.size).astype(np.int16)


GAP_TABLE = _build_gap_table()


def pixel_gap(red: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """Chebyshev gap between sprites for (row, col) centres, -1 on contact."""
    dy = blue[..., 0].astype(int) - red[..., 0] + OFFSET
    dx = blue[..., 1].astype(int) - red[..., 1] + OFFSET
    return GAP_TABLE[dy, dx]


def fold(u: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Reflect an unbounded coordinate into [lo, hi], like a ball between two walls."""
    length = hi - lo
    s = np.mod(u - lo, 2 * length)
    return lo + length - np.abs(s - length)


def trajectory(
    start: np.ndarray, velocity: np.ndarray, num_frames: int, half: int
) -> np.ndarray:
    """Integer centres of a sprite moving on a line with wall bounces."""
    t = np.arange(num_frames, dtype=float)
    u = start[..., None, :] + velocity[..., None, :] * t[:, None]
    return np.rint(fold(u, half, H - 1 - half)).astype(np.int16)
