
import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data, img_as_float
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

SIGMA = 25          # noise standard deviation on the 0-255 scale
SEED = 0
CROP = (60, 190, 128, 128)   # row, col, height, width: face and camera body


def to_u8(x):
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def crop(x, box=CROP):
    r, c, h, w = box
    return x[r:r + h, c:c + w]


def best_gaussian(noisy, clean):
    scores = {s: psnr(clean, np.clip(cv2.GaussianBlur(noisy, (0, 0), s), 0, 1), data_range=1) for s in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0)}
    return max(scores, key=scores.get)


def best_median(noisy, clean):
    scores = {k: psnr(clean, cv2.medianBlur(to_u8(noisy), k) / 255.0, data_range=1) for k in (3, 5, 7)}
    return max(scores, key=scores.get)


def simulate_low_light(rgb, seed=3):
    """Dark, unevenly lit capture: linear light x 2-6 %, Poisson shot noise + Gaussian read noise."""
    lin = rgb ** 2.2
    H, W, _ = rgb.shape
    v, u = np.mgrid[0:H, 0:W]
    illum = 0.06 * (0.25 + 0.75 * np.exp(-((u - 0.8 * W) ** 2 + (v - 0.25 * H) ** 2) / (2 * (0.42 * W) ** 2)))
    rng = np.random.default_rng(seed)
    full_well = 3000.0
    raw = rng.poisson(lin * illum[..., None] * full_well) / full_well + rng.normal(0, 0.0015, lin.shape)
    return np.clip(raw, 0, 1) ** (1 / 2.2)


def clahe_on_L(rgb, clip=3.0, tiles=8):
    lab = cv2.cvtColor(to_u8(rgb), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) / 255.0


def main(show, out_dir):
    # ---------- denoising ----------
    clean = img_as_float(data.camera())
    rng = np.random.default_rng(SEED)
    noisy = clean + rng.normal(0, SIGMA / 255.0, clean.shape)

    gs = best_gaussian(noisy, clean)
    ks = best_median(noisy, clean)
    gauss = np.clip(cv2.GaussianBlur(noisy, (0, 0), gs), 0, 1)
    med = cv2.medianBlur(to_u8(noisy), ks) / 255.0

    rows = [("Noisy input", np.clip(noisy, 0, 1)), (f"Gaussian, sigma={gs} px", gauss), (f"Median {ks}x{ks}", med)]
    print(f"\nDenoising, Gaussian noise sigma = {SIGMA}/255")
    print(f"{'method':<24}{'PSNR (dB)':>10}{'SSIM':>8}")
    for name, img in rows:
        print(f"{name:<24}{psnr(clean, img, data_range=1):>10.2f}{ssim(clean, img, data_range=1):>8.3f}")

    # ---------- low-light enhancement ----------
    gt = img_as_float(data.coffee())
    low = simulate_low_light(gt)
    he = cv2.cvtColor(to_u8(low), cv2.COLOR_RGB2HSV)
    he[..., 2] = cv2.equalizeHist(he[..., 2])
    he = cv2.cvtColor(he, cv2.COLOR_HSV2RGB) / 255.0
    cl = clahe_on_L(low)
    print("\nLow-light enhancement (against the true image)")
    for name, img in [("Low-light input", low), ("Global HE (V channel)", he), ("CLAHE (L channel)", cl)]:
        print(f"{name:<24}{psnr(gt, img, data_range=1):>10.2f}{ssim(gt, img, data_range=1, channel_axis=2):>8.3f}")

    # ---------- figure ----------
    fig, ax = plt.subplots(3, 4, figsize=(16, 12))
    panels = [(clean, "Clean"), (np.clip(noisy, 0, 1), "Noisy"), (gauss, "Gaussian"), (med, "Median")]
    for j, (img, t) in enumerate(panels):
        ax[0, j].imshow(img, cmap="gray", vmin=0, vmax=1); ax[0, j].set_title(t)
        ax[1, j].imshow(crop(img), cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax[1, j].set_title(t + " (zoom)")
    for j, (img, t) in enumerate([(gt, "True image"), (low, "Low light"), (he, "Global HE"), (cl, "CLAHE")]):
        ax[2, j].imshow(np.clip(img, 0, 1)); ax[2, j].set_title(t)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "demo1_results.png")
    fig.savefig(out, dpi=110)
    print(f"\nSaved {out}")
    print("Watch for: Gaussian blurs edges; median keeps edges but erases fine texture;")
    print("CLAHE lifts the shadows and turns invisible dark noise into visible grain.")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Era 1 demo: Gaussian vs median filtering, HE and CLAHE.")
    ap.add_argument("--show", action="store_true", help="open the figure window")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"),
                    help="folder for the figure (default: demos/output)")
    a = ap.parse_args()
    if not a.show:
        plt.switch_backend("Agg")   # no window needed: works without a display
    main(a.show, a.out)
