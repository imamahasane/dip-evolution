import numpy as np
import pytest
import torch

import deepmodels as dm
from conftest import has_weight


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def test_dncnn_size_matches_slide_32():
    assert n_params(dm.DnCNN()) == 555_137          


def test_dncnn_returns_input_minus_predicted_noise():
    m = dm.DnCNN(nb=3).eval()
    with torch.no_grad():                          
        m.model[-1].weight.zero_()
        m.model[-1].bias.zero_()
    x = np.random.default_rng(0).random((16, 16))
    np.testing.assert_allclose(dm.run_gray(m, x), x, atol=1e-6)


def test_zerodce_size_matches_slide_34():
    assert n_params(dm.ZeroDCE()) == 79_416


@pytest.mark.parametrize("a", [-0.9, -0.3, 0.3, 0.9])
def test_zerodce_curve_is_monotone_and_keeps_0_and_1(a):
    m = dm.ZeroDCE().eval()
    with torch.no_grad():
        m.e_conv7.weight.zero_()
        m.e_conv7.bias.fill_(float(np.arctanh(a)))   # tanh(bias) = a everywhere
    ramp = np.repeat(np.linspace(0, 1, 101)[None, :, None], 3, axis=2)
    out, maps = dm.run_zerodce(m, ramp)
    curve = out[0, :, 0]
    assert maps.shape == (24, 1, 101)
    assert curve[0] == pytest.approx(0, abs=1e-6) and curve[-1] == pytest.approx(1, abs=1e-6)
    assert np.all(np.diff(curve) >= -1e-6)
    # The code's a is the paper's -alpha: a > 0 darkens, a < 0 brightens.
    assert (curve[50] < 0.5) == (a > 0)


def test_zerodce_output_stays_in_range_for_any_weights():
    torch.manual_seed(0)
    m = dm.ZeroDCE().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(20)                              
    out, _ = dm.run_zerodce(m, np.random.default_rng(0).random((20, 28, 3)))
    assert out.min() >= -1e-6 and out.max() <= 1 + 1e-6


def test_rrdbnet_upscales_by_four():
    m = dm.RRDBNet(nb=1).eval()
    with torch.no_grad():
        assert m(torch.rand(1, 3, 8, 12)).shape == (1, 3, 32, 48)


def test_swinir_tiling_covers_every_pixel_once_per_tile():
    x = np.random.default_rng(0).random((300, 520))
    np.testing.assert_allclose(dm.run_swinir_gray(torch.nn.Identity(), x, tile=256, overlap=32), x, atol=1e-6)


@pytest.mark.skipif(not has_weight("dncnn_25.pth"), reason="weights not downloaded")
def test_official_dncnn_weights_load_strictly():
    assert n_params(dm.load_dncnn()) == 555_137


@pytest.mark.skipif(not has_weight("Epoch99.pth"), reason="weights not downloaded")
def test_official_zerodce_weights_load_strictly():
    assert n_params(dm.load_zerodce()) == 79_416
