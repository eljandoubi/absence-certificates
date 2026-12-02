import numpy as np
import pytest
import torch

from absentcert.canvas import BLUE, GREY, RED
from absentcert.dataset import cut_windows, make_set, window_table
from absentcert.models import (
    SpaceTimeNet,
    clip_logits,
    count_parameters,
    to_tensor,
    window_logits,
)


def test_parameter_count_matches_the_layer_sizes():
    # 156 + 2616 + 20768 + 41520 + 49 from the layer shapes
    assert count_parameters(SpaceTimeNet()) == 65109


def test_forward_accepts_windows_and_whole_clips():
    net = SpaceTimeNet()
    assert net(torch.zeros(2, 3, 8, 32, 32)).shape == (2,)
    assert net(torch.zeros(3, 3, 24, 32, 32)).shape == (3,)


def test_palette_is_expanded_to_unit_rgb():
    frames = np.zeros((1, 1, 32, 32), dtype=np.uint8)
    frames[0, 0, 0, 0] = RED
    frames[0, 0, 0, 1] = BLUE
    frames[0, 0, 0, 2] = GREY
    x = to_tensor(frames)
    assert x.shape == (1, 3, 1, 32, 32)
    assert x[0, :, 0, 0, 0].tolist() == [1.0, 0.0, 0.0]
    assert x[0, :, 0, 0, 1].tolist() == [0.0, 0.0, 1.0]
    assert x[0, :, 0, 0, 2].tolist() == pytest.approx([128 / 255] * 3, abs=1e-6)
    assert x[0, :, 0, 5, 5].tolist() == [0.0, 0.0, 0.0]


def test_window_logits_match_a_direct_forward_and_the_clip_score_is_their_max():
    torch.manual_seed(0)
    net = SpaceTimeNet()
    videos = make_set("val", 12)
    logits, video_idx, clip = window_logits(net, videos, batch=7)
    _, starts, _ = window_table(videos)
    direct = net(to_tensor(cut_windows(videos, video_idx[:5], starts[:5])))
    assert np.allclose(logits[:5], direct.detach().numpy(), atol=1e-5)
    for i in range(len(videos)):
        assert clip[i] == logits[video_idx == i].max()


def test_clip_logits_match_a_direct_forward_whatever_the_batching():
    torch.manual_seed(0)
    net = SpaceTimeNet()
    videos = make_set("val", 12)
    a = clip_logits(net, videos, batch=5)
    b = clip_logits(net, videos, batch=64)
    assert np.allclose(a, b, atol=1e-5)
    n = int(videos.length[3])
    direct = net(to_tensor(videos.frames[3:4, :n]))
    assert np.isclose(a[3], direct.item(), atol=1e-5)
