import numpy as np
import pytest

from absentcert.dataset import cut_windows, make_set, window_table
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


def test_memory_cap_is_enforced():
    with pytest.raises(ValueError):
        make_set("val", 4001)
