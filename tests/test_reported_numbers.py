import json
import re

import pytest

from conftest import ROOT

README = re.sub(r"\*\*", "", (ROOT / "README.md").read_text(encoding="utf-8"))   # ignore bold markers


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def fmt(value, digits):
    return f"{value:.{digits}f}"


def in_readme_row(*cells):
    """True if the README has a table row with these cells next to each other."""
    return "| " + " | ".join(cells) + " |" in README


# (PSNR, SSIM, LPIPS) as printed in the README table and on slide 47
DENOISE = {
    "noisy": ("20.59", "0.301", "0.646"), "gaussian": ("27.34", "0.638", "0.462"),
    "median": ("26.32", "0.611", "0.416"), "bilateral": ("26.88", "0.572", "0.398"),
    "wavelet": ("27.00", "0.633", "0.397"), "tv": ("28.86", "0.763", "0.303"),
    "nlm": ("29.13", "0.772", "0.223"), "bm3d": ("29.92", "0.808", "0.212"),
    "dncnn": ("30.33", "0.832", "0.160"), "swinir": ("30.74", "0.850", "0.114"),
}


@pytest.mark.parametrize("method", DENOISE)
def test_denoising_table(method):
    m = load("results.json")["denoise_s25"]["methods"][method]
    expected = DENOISE[method]
    assert (fmt(m["psnr"], 2), fmt(m["ssim"], 3), fmt(m["lpips"], 3)) == expected
    assert in_readme_row(*expected)


def test_denoising_numbers_rounded_on_the_slides():
    m = load("results.json")["denoise_s25"]["methods"]
    # slide 2: 20.6, 27.3, 29.9, 30.3, 30.7 dB; slide 22: SSIM 0.64 / 0.57 / 0.76; slide 24: 29.1 dB, SSIM 0.77
    assert [fmt(m[k]["psnr"], 1) for k in ("noisy", "gaussian", "bm3d", "dncnn", "swinir")] == \
        ["20.6", "27.3", "29.9", "30.3", "30.7"]
    assert [fmt(m[k]["ssim"], 2) for k in ("gaussian", "bilateral", "tv", "nlm")] == ["0.64", "0.57", "0.76", "0.77"]
    # slide 49: learned methods beat BM3D by +0.4 to +0.8 dB
    assert fmt(m["dncnn"]["psnr"] - m["bm3d"]["psnr"], 1) == "0.4"
    assert fmt(m["swinir"]["psnr"] - m["bm3d"]["psnr"], 1) == "0.8"


SHIFT = {"noisy": ("15.20", "0.147"), "bm3d_sigma50": ("27.79", "0.729"),
         "dncnn_trained25": ("17.49", "0.192"), "swinir_trained25": ("17.06", "0.180")}


@pytest.mark.parametrize("method", SHIFT)
def test_domain_shift_table(method):
    m = load("results.json")["denoise_s50_shift"][method]
    assert (fmt(m["psnr"], 2), fmt(m["ssim"], 3)) == SHIFT[method]
    assert in_readme_row(*SHIFT[method])


def test_impulse_noise_slide_11():
    p = load("results.json")["impulse"]["psnr"]
    assert [fmt(p[k], 1) for k in ("noisy", "mean3", "median3")] == ["14.7", "22.4", "29.5"]
    assert f"noisy {fmt(p['noisy'], 2)} dB, 3 × 3 mean {fmt(p['mean3'], 2)} dB, 3 × 3 median {fmt(p['median3'], 2)} dB" in README


# (PSNR, SSIM, GT-mean PSNR) as printed in the README
ENHANCE = {
    "low": ("8.63", "0.284", "18.92"), "low_scaled": ("18.92", "0.390", "18.91"),
    "he": ("16.84", "0.406", "17.06"), "gamma": ("14.46", "0.389", "15.24"),
    "clahe": ("11.43", "0.461", "16.25"), "homomorphic": ("13.98", "0.384", "15.74"),
    "msr": ("7.39", "0.314", "12.76"), "lime": ("15.13", "0.361", "15.25"),
    "lime_bm3d": ("16.15", "0.609", "16.21"), "zerodce": ("15.37", "0.398", "16.44"),
    "zerodce_dncnn": ("16.73", "0.682", "19.44"),
}


@pytest.mark.parametrize("method", ENHANCE)
def test_enhancement_table(method):
    m = load("results.json")["enhance"]["methods"][method]
    expected = ENHANCE[method]
    assert (fmt(m["psnr"], 2), fmt(m["ssim"], 3), fmt(m["psnr_gtmean"], 2)) == expected
    assert in_readme_row(*expected)


def test_enhancement_numbers_on_the_slides():
    m = load("results.json")["enhance"]["methods"]
    # slide 26: MSR 7.4 / 0.31, LIME 15.1 / 0.36, LIME + BM3D 16.2 / 0.61; slide 34: SSIM 0.46, 0.40, 0.68
    assert [(fmt(m[k]["psnr"], 1), fmt(m[k]["ssim"], 2)) for k in ("msr", "lime", "lime_bm3d")] == \
        [("7.4", "0.31"), ("15.1", "0.36"), ("16.2", "0.61")]
    assert [fmt(m[k]["ssim"], 2) for k in ("clahe", "zerodce", "zerodce_dncnn")] == ["0.46", "0.40", "0.68"]
    # slide 46: A = 18.9 dB / 0.39, B = 16.2 dB / 0.61, "PSNR prefers A by 2.8 dB"
    assert fmt(m["low_scaled"]["psnr"] - m["lime_bm3d"]["psnr"], 1) == "2.8"


GAN = {"coins": ("23.94", "21.42", "0.692", "0.686"), "page": ("18.75", "16.32", "0.590", "0.593")}


@pytest.mark.parametrize("image", GAN)
def test_gan_table(image):
    r = load("results_gan.json")[image]
    expected = GAN[image]
    got = (fmt(r["bicubic"]["psnr"], 2), fmt(r["realesrgan"]["psnr"], 2),
           fmt(r["bicubic"]["ssim"], 3), fmt(r["realesrgan"]["ssim"], 3))
    assert got == expected
    assert in_readme_row(*expected)


def test_bilateral_sensitivity_footnote():
    r = load("results_sensitivity.json")["bilateral_sigma_r"]
    assert r["best"] == "0.25"
    best = r["values"]["0.25"]
    assert (fmt(best["psnr"], 2), fmt(best["ssim"], 3)) == ("28.12", "0.700")
    # The grid point 0.15 is the reference run's setting. The two files were produced on different
    # machines; OpenCV's float32 bilateral filter differs between them by a few millionths of a dB.
    ref = load("results.json")["denoise_s25"]["methods"]["bilateral"]["psnr"]
    assert r["values"]["0.15"]["psnr"] == pytest.approx(ref, abs=1e-3)


def test_relative_links_in_markdown_point_to_existing_files():
    broken = []
    for md in ROOT.glob("**/*.md"):
        if any(part in (".venv", "venv", "weights", "third_party", ".pytest_cache") for part in md.parts):
            continue
        text = md.read_text(encoding="utf-8")
        targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
        for t in targets:
            if t.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = (md.parent / t.split("#")[0]).resolve()
            if not path.exists():
                broken.append(f"{md.relative_to(ROOT)} -> {t}")
    assert not broken, broken
