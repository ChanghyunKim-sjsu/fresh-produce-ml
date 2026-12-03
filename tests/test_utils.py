import torch

from freshml.utils import get_device, set_seed


def test_set_seed_repeats_random_numbers():
    set_seed(42)
    first = torch.rand(5)
    set_seed(42)
    assert torch.equal(first, torch.rand(5))


def test_get_device_can_hold_a_tensor():
    device = get_device()
    assert torch.ones(1, device=device).item() == 1.0
