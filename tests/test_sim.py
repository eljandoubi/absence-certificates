import numpy as np
import pytest

from absentcert.canvas import BLUE, GREEN, GREEN_MASK, GREY, RED, RED_MASK
from absentcert.sim import (
    FRAME_COUNTS,
    Occluder,
    Sprite,
    build_video,
    make_video,
    stamp,
    video_rng,
)


def static_pair(num_frames, red=(10, 10), blue=(10, 18)):
    return (
        np.tile(np.array(red), (num_frames, 1)),
        np.tile(np.array(blue), (num_frames, 1)),
    )


def test_blue_sliding_into_red_gives_six_contact_frames():
    t = np.arange(16)
    red = np.tile(np.array([10, 10]), (16, 1))
    blue = np.stack([np.full(16, 10), 25 - t], axis=1)
    video = build_video(red, blue)
    assert video.happened
    assert video.duration == 6
    assert np.flatnonzero(video.contact).tolist() == [10, 11, 12, 13, 14, 15]
    assert video.gap[:10].tolist() == [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    assert video.gap_min == -1


def test_static_near_miss_has_gap_two_and_no_event():
    video = build_video(*static_pair(16))
    assert not video.happened
    assert video.duration == 0
    assert video.gap_min == 2
    assert video.determinable
    assert video.occluded_fraction == 0.0
    assert video.windows_observable


def test_occluder_over_the_red_box_makes_a_near_miss_undeterminable():
    occluder = Occluder(6, 6, 9, 9, 4, 8)
    video = build_video(*static_pair(16), occluder=occluder)
    assert video.true_observable.tolist() == [True] * 4 + [False] * 4 + [True] * 8
    assert not video.determinable
    assert video.occluded_fraction == 0.25
    assert not video.windows_observable


def test_hidden_sprites_far_apart_leave_the_video_determinable():
    occluder = Occluder(6, 6, 9, 9, 4, 8)
    video = build_video(*static_pair(16, blue=(10, 25)), occluder=occluder)
    assert video.gap_min == 9
    assert video.determinable
    assert video.occluded_fraction == 0.25


@pytest.mark.parametrize(("blue_col", "determinable"), [(20, False), (21, True)])
def test_a_gap_of_four_pixels_is_near_and_five_is_not(blue_col, determinable):
    occluder = Occluder(6, 6, 9, 9, 4, 8)
    video = build_video(*static_pair(16, blue=(10, blue_col)), occluder=occluder)
    assert video.gap_min == blue_col - 16
    assert video.determinable == determinable


def test_draw_order_puts_the_square_over_the_circle_and_grey_over_all():
    red, blue = static_pair(16, blue=(10, 15))
    green = Sprite(np.tile(np.array([20, 20]), (16, 1)), GREEN_MASK, GREEN)
    hidden = Sprite(np.tile(np.array([10, 10]), (16, 1)), GREEN_MASK, GREEN)
    video = build_video(red, blue, [green, hidden], Occluder(18, 18, 6, 6, 8, 16))
    first, last = video.frames[0], video.frames[15]
    assert first[10, 12] == RED
    assert first[10, 13] == BLUE
    assert (first == RED).sum() == 25
    assert (first == BLUE).sum() == 28
    assert (first == GREEN).sum() == 9
    assert (last == GREEN).sum() == 0
    assert (last == GREY).sum() == 36


def test_stamp_draws_only_the_mask():
    frame = np.zeros((32, 32), dtype=np.uint8)
    stamp(frame, (5, 5), RED_MASK, RED)
    assert (frame == RED).sum() == 25
    assert frame[3:8, 3:8].all()


def test_same_seed_same_video_and_other_seeds_differ():
    a = make_video(video_rng("val", 3))
    b = make_video(video_rng("val", 3))
    c = make_video(video_rng("val", 4))
    d = make_video(video_rng("pool", 3))
    assert np.array_equal(a.frames, b.frames)
    assert not (a.frames.shape == c.frames.shape and np.array_equal(a.frames, c.frames))
    assert not (a.frames.shape == d.frames.shape and np.array_equal(a.frames, d.frames))


@pytest.fixture(scope="module")
def videos():
    return [make_video(video_rng("val", i)) for i in range(300)]


def test_clip_lengths_and_label_balance(videos):
    assert {v.num_frames for v in videos} <= set(FRAME_COUNTS)
    share = np.mean([v.happened for v in videos])
    assert 0.4 < share < 0.6


def test_durations_and_near_miss_gaps_are_spread_over_their_targets(videos):
    durations = [v.duration for v in videos if v.happened]
    gaps = [v.gap_min for v in videos if not v.happened and v.gap_min <= 6]
    assert (np.bincount(durations, minlength=9)[1:] >= 6).all()
    assert (np.bincount(gaps, minlength=7) >= 6).all()


def test_events_are_one_contiguous_run(videos):
    for v in videos:
        idx = np.flatnonzero(v.contact)
        if idx.size:
            assert idx[-1] - idx[0] + 1 == idx.size


def test_pixel_observable_frames_are_truth_observable(videos):
    for v in videos:
        assert not (v.pixel_observable & ~v.true_observable).any()


def test_a_video_the_pixel_rule_accepts_is_determinable(videos):
    for v in videos:
        if v.windows_observable:
            assert v.determinable
