"""Sets of generated videos held as arrays, and their windows."""

from dataclasses import dataclass, fields

import numpy as np

from .canvas import GREY, H, W
from .sim import MAX_FRAMES, MAX_VIDEOS, make_video, video_rng
from .windows import WINDOW, window_any, window_starts


@dataclass
class VideoSet:
    """Palette frames padded to 24 frames, with one entry of every label per video."""

    frames: np.ndarray
    length: np.ndarray
    contact: np.ndarray
    happened: np.ndarray
    duration: np.ndarray
    gap_min: np.ndarray
    determinable: np.ndarray
    occluded_fraction: np.ndarray
    observable: np.ndarray

    def __len__(self) -> int:
        return len(self.length)

    def take(self, index) -> "VideoSet":
        """The videos at the given integer or boolean index."""
        return VideoSet(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def concat(self, other: "VideoSet") -> "VideoSet":
        """This set followed by another one."""
        if len(self) + len(other) > MAX_VIDEOS:
            raise ValueError(f"more than {MAX_VIDEOS} videos in memory")
        return VideoSet(
            **{
                f.name: np.concatenate([getattr(self, f.name), getattr(other, f.name)])
                for f in fields(self)
            }
        )


def make_set(stream: str, count: int, start: int = 0) -> VideoSet:
    """Videos start to start + count of a named stream."""
    if count > MAX_VIDEOS:
        raise ValueError(f"more than {MAX_VIDEOS} videos in memory")
    frames = np.zeros((count, MAX_FRAMES, H, W), dtype=np.uint8)
    contact = np.zeros((count, MAX_FRAMES), dtype=bool)
    rows = []
    for i in range(count):
        video = make_video(video_rng(stream, start + i))
        frames[i, : video.num_frames] = video.frames
        contact[i, : video.num_frames] = video.contact
        rows.append(
            (
                video.num_frames,
                video.happened,
                video.duration,
                video.gap_min,
                video.determinable,
                video.occluded_fraction,
                video.windows_observable,
            )
        )
    length, happened, duration, gap_min, determinable, occluded, observable = (
        np.array(column) for column in zip(*rows, strict=True)
    )
    return VideoSet(
        frames=frames,
        length=length,
        contact=contact,
        happened=happened.astype(bool),
        duration=duration,
        gap_min=gap_min,
        determinable=determinable.astype(bool),
        occluded_fraction=occluded.astype(float),
        observable=observable.astype(bool),
    )


def window_table(videos: VideoSet):
    """Video index, first frame and contact label of every window of every video."""
    if len(videos) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=bool)
    video_idx, starts, labels = [], [], []
    for i in range(len(videos)):
        s = window_starts(int(videos.length[i]))
        video_idx.append(np.full(len(s), i))
        starts.append(s)
        labels.append(window_any(videos.contact[i], s))
    return np.concatenate(video_idx), np.concatenate(starts), np.concatenate(labels)


def window_grey(videos: VideoSet) -> np.ndarray:
    """Whether each window shows a grey pixel, in the order of window_table."""
    video_idx, starts, _ = window_table(videos)
    grey = (videos.frames == GREY).any(axis=(2, 3))
    shown = [
        grey[i, s : s + WINDOW].any() for i, s in zip(video_idx, starts, strict=True)
    ]
    return np.array(shown, dtype=bool)


def cut_windows(videos: VideoSet, video_idx, starts) -> np.ndarray:
    """Palette windows of shape (n, WINDOW, H, W) for the given video and start."""
    out = np.empty((len(video_idx), WINDOW, H, W), dtype=np.uint8)
    for k, (i, s) in enumerate(zip(video_idx, starts, strict=True)):
        out[k] = videos.frames[i, s : s + WINDOW]
    return out
