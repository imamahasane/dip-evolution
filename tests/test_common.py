
import numpy as np
import pytest

import common
import paths


def test_psnr_known_value():
    
    assert common.psnr(np.zeros((8, 8)), np.full((8, 8), 0.1)) == pytest.approx(20.0)


def test_psnr_clips_the_estimate_to_the_valid_range():
    ref = np.full((8, 8), 1.0)
    est = np.full((8, 8), 1.5)
    est[0, 0] = 0.9
    assert common.psnr(ref, est) == pytest.approx(common.psnr(ref, np.clip(est, 0, 1)))


def test_ssim_of_identical_images_is_one():
    rng = np.random.default_rng(0)
    grey, rgb = rng.random((32, 32)), rng.random((32, 32, 3))
    assert common.ssim(grey, grey) == pytest.approx(1.0)
    assert common.ssim(rgb, rgb) == pytest.approx(1.0)


def test_noise_is_reproducible_and_has_the_requested_level():
    x = np.zeros((256, 256))
    a = common.add_gauss(x, 25)
    np.testing.assert_array_equal(a, common.add_gauss(x, 25))          # fixed seed
    assert not np.array_equal(a, common.add_gauss(x, 25, seed=1))
    assert a.std() == pytest.approx(25 / 255, rel=0.02)


def test_to_u8_truncates_and_clips():
    np.testing.assert_array_equal(common.to_u8(np.array([-0.5, 0.0, 0.5, 1.0, 2.0])), [0, 0, 127, 255, 255])


def test_crop_and_zoom_box():
    x = np.random.default_rng(1).random((64, 64))
    assert common.crop(x, (10, 20, 8, 16)).shape == (8, 16)
    b = common.boxed(x, (10, 20, 8, 16))
    assert b.shape == (64, 64, 3) and b.min() >= 0 and b.max() <= 1


def test_test_images_have_the_documented_size():
    assert common.camera().shape == (512, 512)
    assert common.coffee().shape == (400, 600, 3)


def test_missing_weights_give_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WEIGHTS", tmp_path)
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        paths.weight("dncnn_25.pth")
