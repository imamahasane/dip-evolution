
import argparse
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from skimage import data, img_as_float
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim


class DnCNN(nn.Module):
    """DnCNN with batch-norm merged (KAIR layout): conv+ReLU, 15 x (conv+ReLU), conv. Predicts the noise."""
    def __init__(self, nb=17, nc=64):
        super().__init__()
        layers = [nn.Conv2d(1, nc, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(nb - 2):
            layers += [nn.Conv2d(nc, nc, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(nc, 1, 3, padding=1)]
        self.model = nn.Sequential(*layers)

    def forward(self, y):
        return y - self.model(y)          # residual learning: clean = noisy - predicted noise


def run_dncnn(weights, noisy):
    net = DnCNN()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    net.eval()
    with torch.no_grad():
        out = net(torch.from_numpy(noisy.astype(np.float32))[None, None])[0, 0].numpy()
    return np.clip(out, 0, 1)


def main(sigma, weights, seed, out_dir):
    clean = img_as_float(data.camera())
    noisy = clean + np.random.default_rng(seed).normal(0, sigma / 255.0, clean.shape)
    results = [("Noisy input", np.clip(noisy, 0, 1), 0.0)]

    t = time.perf_counter(); g = np.clip(cv2.GaussianBlur(noisy, (0, 0), 1.0 if sigma <= 25 else 1.5), 0, 1)
    results.append(("Gaussian filter (Era 1)", g, time.perf_counter() - t))

    try:
        import bm3d
        t = time.perf_counter(); b = np.clip(bm3d.bm3d(noisy, sigma_psd=sigma / 255.0), 0, 1)
        results.append((f"BM3D, told sigma={sigma} (Era 2)", b, time.perf_counter() - t))
    except ImportError:
        print("bm3d not installed: pip install bm3d  (skipping BM3D)")

    if os.path.exists(weights):
        t = time.perf_counter(); d = run_dncnn(weights, noisy)
        results.append(("DnCNN, trained sigma=25 (Era 3)", d, time.perf_counter() - t))
    else:
        print(f"DnCNN weights not found at {weights}. Run:  python scripts/download_models.py --light")

    print(f"\nGaussian noise sigma = {sigma}/255, seed {seed}")
    print(f"{'method':<34}{'PSNR (dB)':>10}{'SSIM':>8}{'seconds':>10}")
    for name, img, sec in results:
        print(f"{name:<34}{psnr(clean, img, data_range=1):>10.2f}{ssim(clean, img, data_range=1):>8.3f}{sec:>10.3f}")

    r, c, h, w = 60, 190, 128, 128
    fig, ax = plt.subplots(2, len(results), figsize=(4 * len(results), 8))
    for j, (name, img, _) in enumerate(results):
        ax[0, j].imshow(img, cmap="gray", vmin=0, vmax=1); ax[0, j].set_title(f"{name}\n{psnr(clean, img, data_range=1):.2f} dB", fontsize=10)
        ax[1, j].imshow(img[r:r + h, c:c + w], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"demo2_sigma{sigma}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"\nSaved {out}")
    if sigma != 25:
        print("Note: DnCNN was trained only at sigma = 25. Outside its training data it fails - this is domain shift.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gaussian filter vs BM3D vs DnCNN on the same noisy image.")
    ap.add_argument("--sigma", type=int, default=25, help="noise standard deviation on the 0-255 scale")
    here = os.path.dirname(os.path.abspath(__file__))
    default_w = os.path.join(here, "..", "weights", "dncnn_25.pth")
    if not os.path.exists(default_w):
        default_w = os.path.join(here, "dncnn_25.pth")
    ap.add_argument("--weights", default=os.path.normpath(default_w))
    ap.add_argument("--seed", type=int, default=None, help="noise seed (default: 0 for sigma 25, 1 otherwise, as in the slides)")
    ap.add_argument("--out", default=os.path.join(here, "output"), help="folder for the figure (default: demos/output)")
    a = ap.parse_args()
    if a.sigma <= 0:
        ap.error("--sigma must be positive")
    plt.switch_backend("Agg")   # the figure is only saved, never shown
    main(a.sigma, a.weights, a.seed if a.seed is not None else (0 if a.sigma == 25 else 1), a.out)
