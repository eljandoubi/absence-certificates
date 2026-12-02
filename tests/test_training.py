import numpy as np
import pytest

from absentcert.dataset import make_set
from absentcert.training import (
    WindowSampler,
    train_clip_classifier,
    train_window_detector,
    training_windows,
)


def test_sampler_is_balanced_and_draws_positives_by_video():
    video_idx = np.array([0] * 6 + [1] * 6 + [2] * 4)
    labels = np.array([True] + [False] * 5 + [True] * 5 + [False] + [False] * 4)
    sampler = WindowSampler(labels, video_idx)
    rng = np.random.default_rng(0)
    first_video = 0
    total = 0
    for _ in range(200):
        batch = sampler.draw(rng, 20)
        assert labels[batch[:10]].all()
        assert not labels[batch[10:]].any()
        first_video += (video_idx[batch[:10]] == 0).sum()
        total += 10
    assert 0.4 < first_video / total < 0.6


def test_extra_videos_are_negative_whatever_the_simulator_says():
    videos = make_set("val", 30)
    _, _, truth = training_windows(videos)
    first_event = int(np.flatnonzero(videos.happened[5:])[0]) + 5
    video_idx, _, labels = training_windows(videos, n_labelled=first_event)
    assert np.array_equal(
        labels[video_idx < first_event], truth[video_idx < first_event]
    )
    assert not labels[video_idx >= first_event].any()
    assert truth[video_idx >= first_event].any()


def test_window_training_is_deterministic_for_a_seed():
    videos = make_set("val", 24)
    _, first = train_window_detector(videos, steps=3, seed=1, batch=8)
    _, again = train_window_detector(videos, steps=3, seed=1, batch=8)
    _, other = train_window_detector(videos, steps=3, seed=2, batch=8)
    assert first == again
    assert first != other


def test_clip_training_is_deterministic_for_a_seed():
    videos = make_set("val", 24)
    _, first = train_clip_classifier(videos, steps=3, seed=1, batch=4)
    _, again = train_clip_classifier(videos, steps=3, seed=1, batch=4)
    assert first == again
    assert np.isfinite(first).all()


@pytest.mark.parametrize("train", [train_window_detector, train_clip_classifier])
def test_loss_falls_on_a_small_problem(train):
    videos = make_set("val", 60)
    _, losses = train(videos, steps=80, seed=0, batch=16)
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
