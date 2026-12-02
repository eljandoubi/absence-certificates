"""Seeded generator of short videos with exact labels."""

from dataclasses import dataclass

import numpy as np

from .canvas import (
    BLUE,
    BLUE_HALF,
    BLUE_MASK,
    GREEN,
    GREEN_MASK,
    GREY,
    RED,
    RED_HALF,
    RED_MASK,
    YELLOW,
    YELLOW_MASK,
    H,
    W,
)
from .geometry import pixel_gap, trajectory
from .observe import pixel_observable, true_observable
from .windows import window_all, window_starts

MAX_FRAMES = 24
FRAME_COUNTS = (16, 18, 20, 22, 24)
MAX_VIDEOS = 4000
NEAR_GAP = 4
FAR_GAP = 7
STREAMS = {
    "train0": 10,
    "train1": 11,
    "train2": 12,
    "val": 20,
    "calib": 30,
    "pool": 40,
    "test": 50,
    "unlabelled": 60,
}


@dataclass(frozen=True)
class Sprite:
    """A distractor: integer centres per frame, a mask and a palette code."""

    path: np.ndarray
    mask: np.ndarray
    code: int


@dataclass(frozen=True)
class Occluder:
    """A grey rectangle shown on frames start to stop (exclusive)."""

    top: int
    left: int
    height: int
    width: int
    start: int
    stop: int


@dataclass(frozen=True)
class Video:
    """Palette frames of shape (T, H, W) with the exact labels derived from them."""

    frames: np.ndarray
    gap: np.ndarray
    true_observable: np.ndarray
    pixel_observable: np.ndarray

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def contact(self) -> np.ndarray:
        return self.gap < 0

    @property
    def happened(self) -> bool:
        return bool(self.contact.any())

    @property
    def duration(self) -> int:
        return int(self.contact.sum())

    @property
    def gap_min(self) -> int:
        return int(self.gap.min())

    @property
    def determinable(self) -> bool:
        """Every frame whose gap is at most NEAR_GAP is observable."""
        return bool(self.true_observable[self.gap <= NEAR_GAP].all())

    @property
    def occluded_fraction(self) -> float:
        return float(1.0 - self.true_observable.mean())

    @property
    def windows_observable(self) -> bool:
        """Every window of 8 frames has only pixel-observable frames."""
        starts = window_starts(self.num_frames)
        return bool(window_all(self.pixel_observable, starts).all())


def stamp(frame: np.ndarray, centre, mask: np.ndarray, code: int) -> None:
    """Draw a mask centred on (row, col) into a frame, in place."""
    half = mask.shape[0] // 2
    y, x = int(centre[0]) - half, int(centre[1]) - half
    frame[y : y + mask.shape[0], x : x + mask.shape[1]][mask] = code


def render(red, blue, distractors=(), occluder=None) -> np.ndarray:
    """Frames drawn bottom to top: distractors, circle, square, occluder."""
    frames = np.zeros((len(red), H, W), dtype=np.uint8)
    for t, frame in enumerate(frames):
        for sprite in distractors:
            stamp(frame, sprite.path[t], sprite.mask, sprite.code)
        stamp(frame, blue[t], BLUE_MASK, BLUE)
        stamp(frame, red[t], RED_MASK, RED)
    if occluder is not None:
        o = occluder
        frames[
            o.start : o.stop, o.top : o.top + o.height, o.left : o.left + o.width
        ] = GREY
    return frames


def build_video(red, blue, distractors=(), occluder=None) -> Video:
    """Render hand-given integer centre paths and attach the exact labels."""
    red = np.asarray(red)
    blue = np.asarray(blue)
    frames = render(red, blue, distractors, occluder)
    return Video(
        frames=frames,
        gap=pixel_gap(red, blue),
        true_observable=true_observable(red, blue, frames == GREY),
        pixel_observable=pixel_observable(frames),
    )


def _accepted(gap: np.ndarray, kind: str, target: int) -> np.ndarray:
    """Which proposals (rows of per-frame gaps) realise the kind and target."""
    contact = gap < 0
    count = contact.sum(axis=1)
    if kind == "event":
        first = contact.argmax(axis=1)
        last = gap.shape[1] - 1 - contact[:, ::-1].argmax(axis=1)
        return (count == target) & (last - first + 1 == count)
    closest = gap.min(axis=1)
    if kind == "near_miss":
        return (count == 0) & (closest == target)
    return (count == 0) & (closest >= FAR_GAP)


REACH = {"event": 9.0, "near_miss": 15.0, "far": 22.0}
TOP_SPEED = {"event": 6.0, "near_miss": 4.0, "far": 2.0}


def _propose(rng, k: int, num_frames: int, kind: str):
    """Random relative motions that pass their closest approach near mid-clip."""
    t_close = rng.uniform(0.3, 0.7, size=k) * num_frames
    meet = rng.uniform(8, 24, size=(k, 2))
    angle = rng.uniform(0, 2 * np.pi, size=k)
    speed = np.exp(rng.uniform(np.log(0.3), np.log(TOP_SPEED[kind]), size=k))
    direction = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    offset = rng.uniform(-REACH[kind], REACH[kind], size=k)[:, None] * normal
    v_red = rng.uniform(-2.5, 2.5, size=(k, 2))
    v_blue = v_red + speed[:, None] * direction
    red_start = meet - 0.5 * offset - v_red * t_close[:, None]
    blue_start = meet + 0.5 * offset - v_blue * t_close[:, None]
    return red_start, v_red, blue_start, v_blue


def sample_pair(rng, num_frames: int, kind: str, target: int):
    """Centre paths of the red and blue sprites that realise the kind and target."""
    for _ in range(200):
        red_start, v_red, blue_start, v_blue = _propose(rng, 256, num_frames, kind)
        red = trajectory(red_start, v_red, num_frames, RED_HALF)
        blue = trajectory(blue_start, v_blue, num_frames, BLUE_HALF)
        hits = np.flatnonzero(_accepted(pixel_gap(red, blue), kind, target))
        if hits.size:
            return red[hits[0]], blue[hits[0]]
    raise RuntimeError(f"no {kind} with target {target} in {num_frames} frames")


def sample_distractors(rng, num_frames: int):
    """One to three green squares or yellow disks moving on bouncing lines."""
    sprites = []
    for _ in range(rng.integers(1, 4)):
        mask, code = (
            (GREEN_MASK, GREEN) if rng.random() < 0.5 else (YELLOW_MASK, YELLOW)
        )
        half = mask.shape[0] // 2
        start = rng.uniform(half, H - 1 - half, size=2)
        angle = rng.uniform(0, 2 * np.pi)
        velocity = rng.uniform(0.3, 3.0) * np.array([np.sin(angle), np.cos(angle)])
        path = trajectory(start, velocity, num_frames, half)
        sprites.append(Sprite(path, mask, code))
    return sprites


def sample_occluder(rng, red, blue, gap) -> Occluder | None:
    """No occluder, one aimed at the closest approach, or one placed at random."""
    num_frames = len(red)
    draw = rng.random()
    if draw < 0.35:
        return None
    height, width = rng.integers(6, 17, size=2)
    length = int(rng.integers(3, num_frames + 1))
    if draw < 0.75:
        contact = np.flatnonzero(gap < 0)
        key = int(np.median(contact)) if contact.size else int(gap.argmin())
        centre = (red[key] + blue[key]) / 2 + rng.integers(-3, 4, size=2)
        top = int(np.clip(np.rint(centre[0] - height / 2), 0, H - height))
        left = int(np.clip(np.rint(centre[1] - width / 2), 0, W - width))
        start = max(0, key - int(rng.integers(0, length)))
    else:
        top = int(rng.integers(0, H - height + 1))
        left = int(rng.integers(0, W - width + 1))
        start = int(rng.integers(0, num_frames - length + 1))
    return Occluder(
        top, left, int(height), int(width), start, min(num_frames, start + length)
    )


def make_video(rng) -> Video:
    """Draw clip length, target and shapes from rng, then render and label."""
    num_frames = int(rng.choice(FRAME_COUNTS))
    draw = rng.random()
    if draw < 0.5:
        kind, target = "event", int(rng.integers(1, 9))
    elif draw < 0.875:
        kind, target = "near_miss", int(rng.integers(0, 7))
    else:
        kind, target = "far", 0
    red, blue = sample_pair(rng, num_frames, kind, target)
    distractors = sample_distractors(rng, num_frames)
    occluder = sample_occluder(rng, red, blue, pixel_gap(red, blue))
    return build_video(red, blue, distractors, occluder)


def video_rng(stream: str, index: int) -> np.random.Generator:
    """The generator of video number index in a named stream."""
    return np.random.default_rng([STREAMS[stream], index])
