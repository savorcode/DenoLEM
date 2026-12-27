"""Checks that run without the pretrained weights."""

import numpy as np
import pytest
import torch

from denolem import GROUPS, DenoLEM, resolve_montage
from denolem.preprocess import windows

NAMES = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return DenoLEM().eval().requires_grad_(False)


def signal(batch, channels, samples):
    return np.random.default_rng(0).normal(0, 20, (batch, channels, samples)).astype("float32")


def test_encoder_size(model):
    assert sum(p.numel() for p in model.parameters()) == 101_295_360


@pytest.mark.parametrize("sfreq", [160, 200, 256, 500])
def test_output_shapes(model, sfreq):
    x = signal(2, len(NAMES), 5 * sfreq)
    default = model(x, NAMES, sfreq=sfreq)
    region = model(x, NAMES, sfreq=sfreq, readout="region")
    assert default.shape == (2, 2 * len(GROUPS) * 768)
    assert region.shape == (2, len(GROUPS) * 768)
    torch.testing.assert_close(default[:, :region.shape[1]], region)
    assert model(x, NAMES, sfreq=sfreq, readout="mean").shape == (2, 768)


def test_groups_without_electrodes_are_zero(model):
    means, stds = model(signal(1, 1, 400), ["C3"]).reshape(2, len(GROUPS), 768)
    for features in (means, stds):
        active = [name for name, row in zip(GROUPS, features) if row.any()]
        assert active == ["lateral_sensorimotor_L"]


def test_channel_order_does_not_matter(model):
    x, order = signal(1, len(NAMES), 800), [3, 0, 6, 2, 5, 1, 4]
    a = model(x, NAMES)
    b = model(x[:, order], [NAMES[i] for i in order])
    assert torch.allclose(a, b, atol=1e-4)


def test_channel_names():
    _, membership, valid = resolve_montage(["EEG C3-REF", "T3", "Cz"])
    assert valid.all()
    assert membership.sum(0).tolist() == [1, 1, 2]  # midline electrodes join both hemispheres
    assert resolve_montage(["C3", "Fpz-Cz"])[2].tolist() == [True, True]
    with pytest.warns(UserWarning, match="Fpz-XYZ"):
        assert resolve_montage(["C3", "Fpz-XYZ"])[2].tolist() == [True, False]
    with pytest.raises(ValueError):
        resolve_montage(["ECG"])


def test_template_coordinates():
    # The weights depend on these coordinates (metres), whatever the MNE version.
    xyz = resolve_montage(["C3", "Cz", "Oz"])[0]
    expected = torch.tensor([[-0.0653581, -0.0116317, 0.064358], [0.0004009, -0.009167, 0.100244], [0.0001076, -0.114892, 0.014657]])
    assert torch.allclose(xyz, expected, atol=1e-6)


def test_last_window_is_padded():
    x, valid, lengths = windows(signal(1, 2, 500), 200, torch.tensor([True, True]))
    assert x.shape == (2, 2, 320)
    assert lengths.tolist() == [320, 80]
    assert valid.sum().item() == 2 * 400


def test_gradients_reach_the_encoder():
    model = DenoLEM()
    model(signal(1, len(NAMES), 400), NAMES).square().mean().backward()
    assert model.encoder.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
