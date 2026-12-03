
import json

import cv2
import numpy as np
import pytest

import common
import exp_enhance
import exp_misc


def test_low_light_simulation_is_identical_in_demo_and_experiment(load_script):
    demo1 = load_script("demos/demo1_classical.py", "demo1_classical")
    gt = common.coffee()
    low, illum = exp_enhance.simulate_low_light(gt)
    np.testing.assert_array_equal(low, demo1.simulate_low_light(gt))
    # "2-6 % of normal light" (slides 12 and 26)
    assert illum.max() == pytest.approx(0.06) and illum.min() > 0.018


def _canny_nms(img):
    g = cv2.GaussianBlur(img, (0, 0), 2.0)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return mag, exp_misc.non_max_suppression(mag, np.rad2deg(np.arctan2(gy, gx)) % 180)


@pytest.mark.parametrize("transpose", [False, True])
def test_non_max_suppression_thins_an_edge_to_one_pixel(transpose):
    x = np.zeros((40, 40))
    x[:, 21:] = 1.0
    x[:, 20] = 0.3                     
    if transpose:                      
        x = x.T
    mag, nms = _canny_nms(x)
    kept = nms[6:-6, 6:-6] > 0.5 * mag.max()
    across = kept.sum(axis=0 if transpose else 1)
    assert np.all(across == 1)          
    assert np.all(nms[nms > 0] == mag[nms > 0])   


def test_lime_brightens_and_returns_a_valid_illumination_map():
    img = 0.05 + 0.1 * np.random.default_rng(0).random((24, 32, 3))
    out, T0, T = exp_enhance.lime(img)
    np.testing.assert_array_equal(T0, img.max(axis=2))   # initial map: max of R, G, B
    assert T.shape == (24, 32) and T.min() >= 1e-3 and T.max() <= 1
    assert np.all(out >= img - 1e-12) and out.max() <= 1  # dividing by T <= 1 can only brighten


def test_classical_enhancers_return_valid_images():
    low = exp_enhance.simulate_low_light(common.coffee())[0][:64, :96]
    for fn in (exp_enhance.he_v, exp_enhance.clahe_l, exp_enhance.gamma, exp_enhance.homomorphic_v, exp_enhance.msr):
        out = fn(low)
        assert out.shape == low.shape, fn.__name__
        assert out.min() >= 0 and out.max() <= 1, fn.__name__
        assert out.mean() > low.mean(), fn.__name__      # every one of them brightens a dark image


def test_ddpm_schedule_matches_saved_results_and_slide_41(root):
    _, abar = exp_misc.ddpm_schedule()
    saved = json.loads((root / "results" / "results_misc_diffusion.json").read_text())["diffusion"]["abar"]
    for t, value in saved.items():
        assert abar[int(t)] == pytest.approx(value, rel=1e-9)
    assert [round(float(abar[t]), 3) for t in (50, 150, 300, 600, 999)] == [0.970, 0.786, 0.394, 0.026, 0.0]


def test_every_misc_part_is_registered():
    assert list(exp_misc.PARTS) == ["measure", "fft", "canny", "thresh", "wavelet", "nlm", "bm3d",
                                    "cnn", "diffusion", "halluc", "sam"]
