"""Frame observability from the area the occluder covers around the sprites."""

import numpy as np

from .canvas import BLUE, BLUE_HALF, GREY, RED, RED_HALF, H, W

COVER_LIMIT = 0.20
MARGIN = 2


def grow(y0, y1, x0, x1) -> np.ndarray:
    """Inclusive boxes (frames, 4) as (y0, y1, x0, x1), grown by MARGIN and clipped."""
    y0, y1, x0, x1 = (np.asarray(v, dtype=np.int64) for v in (y0, y1, x0, x1))
    return np.stack(
        [
            np.clip(y0 - MARGIN, 0, H - 1),
            np.clip(y1 + MARGIN, 0, H - 1),
            np.clip(x0 - MARGIN, 0, W - 1),
            np.clip(x1 + MARGIN, 0, W - 1),
        ],
        axis=1,
    )


def _grey_in_boxes(integral: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Number of grey pixels inside one inclusive box per frame."""
    t = np.arange(integral.shape[0])
    y0, y1, x0, x1 = boxes.T
    return (
        integral[t, y1 + 1, x1 + 1]
        - integral[t, y0, x1 + 1]
        - integral[t, y1 + 1, x0]
        + integral[t, y0, x0]
    )


def cover_fraction(box_a: np.ndarray, box_b: np.ndarray, grey: np.ndarray):
    """Share of the union of two boxes per frame that grey pixels cover."""
    integral = np.zeros((grey.shape[0], H + 1, W + 1), dtype=np.int32)
    integral[:, 1:, 1:] = grey.cumsum(axis=1).cumsum(axis=2)
    ya0, ya1, xa0, xa1 = box_a.T
    yb0, yb1, xb0, xb1 = box_b.T
    inter = np.stack(
        [
            np.maximum(ya0, yb0),
            np.minimum(ya1, yb1),
            np.maximum(xa0, xb0),
            np.minimum(xa1, xb1),
        ],
        axis=1,
    )
    overlaps = (inter[:, 1] >= inter[:, 0]) & (inter[:, 3] >= inter[:, 2])
    area_a = (ya1 - ya0 + 1) * (xa1 - xa0 + 1)
    area_b = (yb1 - yb0 + 1) * (xb1 - xb0 + 1)
    area_i = np.where(
        overlaps, (inter[:, 1] - inter[:, 0] + 1) * (inter[:, 3] - inter[:, 2] + 1), 0
    )
    grey_i = np.where(overlaps, _grey_in_boxes(integral, inter), 0)
    grey_union = (
        _grey_in_boxes(integral, box_a) + _grey_in_boxes(integral, box_b) - grey_i
    )
    return grey_union / (area_a + area_b - area_i)


def true_observable(red: np.ndarray, blue: np.ndarray, grey: np.ndarray):
    """Frames where the occluder covers under 20 percent of the grown true boxes."""
    box_red = grow(
        red[:, 0] - RED_HALF,
        red[:, 0] + RED_HALF,
        red[:, 1] - RED_HALF,
        red[:, 1] + RED_HALF,
    )
    box_blue = grow(
        blue[:, 0] - BLUE_HALF,
        blue[:, 0] + BLUE_HALF,
        blue[:, 1] - BLUE_HALF,
        blue[:, 1] + BLUE_HALF,
    )
    return cover_fraction(box_red, box_blue, grey) < COVER_LIMIT


def _visible_box(mask: np.ndarray):
    """Inclusive bounding box (frames, 4) of the True pixels per frame, and presence."""
    rows = mask.any(axis=2)
    cols = mask.any(axis=1)
    present = rows.any(axis=1)
    y0 = rows.argmax(axis=1)
    y1 = H - 1 - rows[:, ::-1].argmax(axis=1)
    x0 = cols.argmax(axis=1)
    x1 = W - 1 - cols[:, ::-1].argmax(axis=1)
    return y0, y1, x0, x1, present


def _touches_sprite(frames: np.ndarray) -> np.ndarray:
    """Frames where a grey pixel sits next to (or on the edge of) a visible sprite."""
    sprite = (frames == RED) | (frames == BLUE)
    padded = np.pad(sprite, ((0, 0), (1, 1), (1, 1)))
    near = np.zeros_like(sprite)
    for dy in range(3):
        for dx in range(3):
            near |= padded[:, dy : dy + H, dx : dx + W]
    return (near & (frames == GREY)).any(axis=(1, 2))


def pixel_observable(frames: np.ndarray) -> np.ndarray:
    """Pixel-only rule: both sprites seen, no grey touching them, under 20 percent."""
    # implies true_observable for one rectangular occluder, the only kind sim.py draws
    *box_red, red_seen = _visible_box(frames == RED)
    *box_blue, blue_seen = _visible_box(frames == BLUE)
    cover = cover_fraction(grow(*box_red), grow(*box_blue), frames == GREY)
    clear = ~_touches_sprite(frames)
    return red_seen & blue_seen & clear & (cover < COVER_LIMIT)
