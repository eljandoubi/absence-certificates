import pickle

import pytest
import torch

from absentcert.models import SpaceTimeNet
from absentcert.runs import load_net, run_name


class Payload:
    pass


def test_load_net_returns_the_saved_weights_in_evaluation_mode(tmp_path):
    net = SpaceTimeNet()
    torch.save(net.state_dict(), tmp_path / f"{run_name('window', 8, 0)}.pt")
    loaded = load_net(tmp_path, "window", 8, 0)
    assert not loaded.training
    for saved, read in zip(net.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(saved, read)


def test_load_net_refuses_a_checkpoint_that_holds_more_than_weights(tmp_path):
    torch.save({"weights": Payload()}, tmp_path / f"{run_name('clip', 8, 0)}.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_net(tmp_path, "clip", 8, 0)
