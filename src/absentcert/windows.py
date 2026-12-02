"""Windows of 8 frames with stride 2 over a clip."""

import numpy as np

WINDOW = 8
STRIDE = 2


def window_starts(num_frames: int) -> np.ndarray:
    """First frame of every window that fits in a clip of num_frames frames."""
    return np.arange(0, num_frames - WINDOW + 1, STRIDE)


def window_any(flags: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """For each window, whether any of its frames is flagged."""
    return np.array([flags[s : s + WINDOW].any() for s in starts], dtype=bool)


def window_all(flags: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """For each window, whether all of its frames are flagged."""
    return np.array([flags[s : s + WINDOW].all() for s in starts], dtype=bool)
