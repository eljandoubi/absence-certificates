import numpy as np
import pytest

from absentcert.canvas import GREY
from absentcert.dataset import (
    VideoSet,
    cut_windows,
    make_set,
    window_grey,
    window_table,
)
from absentcert.sim import make_video, video_rng
from absentcert.windows import WINDOW


@pytest.fixture(scope="module")
def small_set():
    return make_set("val", 40)


def test_set_matches_the_single_video_generator(small_set):
    video = make_video(video_rng("val", 7))
    n = video.num_frames
    assert small_set.length[7] == n
    assert np.array_equal(small_set.frames[7, :n], video.frames)
    assert not small_set.frames[7, n:].any()
    assert small_set.happened[7] == video.happened
    assert small_set.duration[7] == video.duration
    assert small_set.observable[7] == video.windows_observable


def test_start_offsets_the_stream(small_set):
    later = make_set("val", 5, start=10)
    assert np.array_equal(later.frames[2], small_set.frames[12])


def test_take_and_concat_round_trip(small_set):
    head = small_set.take(np.arange(10))
    tail = small_set.take(np.arange(10, 40))
    joined = head.concat(tail)
    assert len(joined) == 40
    assert np.array_equal(joined.frames, small_set.frames)
    assert small_set.take(small_set.happened).happened.all()


def test_window_table_counts_and_labels(small_set):
    video_idx, starts, labels = window_table(small_set)
    expected = ((small_set.length - WINDOW) // 2 + 1).sum()
    assert len(video_idx) == expected
    assert starts.max() == 16
    for i in np.flatnonzero(small_set.happened):
        assert labels[video_idx == i].any()


def test_absent_videos_have_only_negative_windows(small_set):
    video_idx, _, labels = window_table(small_set)
    absent = ~small_set.happened[video_idx]
    assert not labels[absent].any()
    assert labels[~absent].any()


def test_cut_windows_returns_the_requested_frames(small_set):
    windows = cut_windows(small_set, np.array([3, 5]), np.array([0, 4]))
    assert windows.shape == (2, WINDOW, 32, 32)
    assert np.array_equal(windows[1], small_set.frames[5, 4:12])


def video_with_grey(length, grey_frames):
    """A set of one video with a grey pixel in the given frames and nothing else."""
    frames = np.zeros((1, 24, 32, 32), dtype=np.uint8)
    frames[0, np.array(grey_frames, dtype=int), 3, 3] = GREY
    return VideoSet(
        frames=frames,
        length=np.array([length]),
        contact=np.zeros((1, 24), dtype=bool),
        happened=np.zeros(1, dtype=bool),
        duration=np.zeros(1, dtype=int),
        gap_min=np.zeros(1, dtype=int),
        determinable=np.ones(1, dtype=bool),
        occluded_fraction=np.zeros(1),
        observable=np.ones(1, dtype=bool),
    )


def test_window_grey_marks_the_windows_that_contain_a_grey_frame():
    # a 16 frame clip has windows of 8 frames from frame 0, 2, 4, 6 and 8
    assert window_grey(video_with_grey(16, [5, 6])).tolist() == [True] * 4 + [False]
    assert window_grey(video_with_grey(16, [14])).tolist() == [False] * 4 + [True]
    assert not window_grey(video_with_grey(16, [])).any()


def test_window_grey_follows_the_video_by_video_order_of_window_table():
    pair = video_with_grey(16, [14]).concat(video_with_grey(18, [0]))
    assert window_grey(pair).tolist() == [False] * 4 + [True, True] + [False] * 5


def test_memory_cap_is_enforced():
    with pytest.raises(ValueError):
        make_set("val", 4001)
