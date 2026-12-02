"""Canvas constants, palette and sprite masks."""

import numpy as np

H = 32
W = 32
BACKGROUND, RED, BLUE, GREEN, YELLOW, GREY = range(6)
PALETTE = np.array(
    [
        [0, 0, 0],
        [255, 0, 0],
        [0, 0, 255],
        [0, 255, 0],
        [255, 255, 0],
        [128, 128, 128],
    ],
    dtype=np.uint8,
)


def disk_mask(radius: int) -> np.ndarray:
    """Boolean disk of the given radius on a square grid of side 2 * radius + 1."""
    r = np.arange(-radius, radius + 1)
    return r[:, None] ** 2 + r[None, :] ** 2 <= radius**2


RED_HALF = 2
BLUE_HALF = 3
RED_MASK = np.ones((2 * RED_HALF + 1, 2 * RED_HALF + 1), dtype=bool)
BLUE_MASK = disk_mask(BLUE_HALF)
GREEN_MASK = np.ones((3, 3), dtype=bool)
YELLOW_MASK = disk_mask(2)


def to_rgb(frames: np.ndarray) -> np.ndarray:
    """Expand palette indices of shape (..., H, W) to RGB of shape (..., H, W, 3)."""
    return PALETTE[frames]
