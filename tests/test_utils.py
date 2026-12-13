import random

import numpy as np
import torch

from mnist_repro.model import Net
from mnist_repro.utils import get_git_info, select_device, set_seed


def test_set_seed_makes_random_numbers_reproducible() -> None:
    set_seed(123)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(123)
    second = (random.random(), np.random.rand(), torch.rand(1).item())
    assert first == second


def test_set_seed_makes_model_initialization_reproducible() -> None:
    set_seed(1)
    model_a = Net()
    set_seed(1)
    model_b = Net()
    for a, b in zip(model_a.parameters(), model_b.parameters(), strict=True):
        assert torch.equal(a, b)


def test_select_device_returns_cpu_when_accel_is_disabled() -> None:
    assert select_device(use_accel=False) == torch.device("cpu")


def test_get_git_info_has_commit_and_dirty() -> None:
    assert set(get_git_info()) == {"commit", "dirty"}
