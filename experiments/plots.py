import cv2
import numpy as np
import pywt

from common import ERA, GRID, INK, SOFT, plt, savefig, to_u8


def noise_histogram(x, y, sigma=25):
    """Histogram of the added noise y - x (grey levels) against the N(0, sigma^2) density. Slide 9."""
    n = (y - x).ravel() * 255
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(n, bins=120, range=(-100, 100), density=True, color=ERA[1], alpha=0.85, label="measured noise values")
    t = np.linspace(-100, 100, 400)
    ax.plot(t, np.exp(-t ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi)), color=INK, lw=2.5,
            label=f"N(0, {sigma}²)")
    ax.set_yticks([])
    ax.set_xlabel("noise value (grey levels)")
    ax.legend(frameon=False, labelcolor=INK, fontsize=13, loc="upper left", bbox_to_anchor=(0, 1.32), ncol=2)
    return savefig(fig, "noise_hist")


def wavelet_histogram(x):
    hh = pywt.wavedec2(x, "haar", level=2)[-1][2].ravel()
    s = hh.std()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(hh, bins=161, range=(-8 * s, 8 * s), density=True, color=ERA[2], alpha=0.9,
            label="finest diagonal wavelet coefficients")
    tt = np.linspace(-8 * s, 8 * s, 400)
    ax.plot(tt, np.exp(-tt ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi)), color=INK, lw=2, label="Gaussian, same variance")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, None)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.legend(frameon=False, labelcolor=INK, fontsize=12, loc="upper left", bbox_to_anchor=(0, 1.3), ncol=1)
    return savefig(fig, "wav_hist")


def enhancement_histograms(low, he, clahe):
    """V-channel (HSV) histograms of the low-light input, global HE and CLAHE. Slide 12."""
    fig, axs = plt.subplots(1, 3, figsize=(12, 2.6), sharey=False)
    for ax, (img, col, lab) in zip(axs, [(low, SOFT, "Low-light input"), (he, ERA[1], "Global HE"), (clahe, ERA[1], "CLAHE")]):
        v = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2HSV)[..., 2].ravel()
        ax.hist(v, bins=64, range=(0, 255), color=col, alpha=0.9)
        ax.set_title(lab, color=INK, fontsize=16, loc="left")
        ax.set_yticks([])
        ax.set_xticks([0, 128, 255])
    return savefig(fig, "enh_histograms")


def zerodce_curves():
    I = np.linspace(0, 1, 200)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, c in zip([-0.5, 0.0, 0.5, 1.0], ["#94A3B8", SOFT, ERA[3], "#A78BFA"]):
        axs[0].plot(I, I + a * I * (1 - I), color=c, lw=3, label=f"α = {a:+.1f}")
    axs[0].set_title("One step: LE(I) = I + αI(1 − I)", fontsize=16, color=INK, loc="left")
    axs[0].legend(frameon=False, labelcolor=INK, fontsize=13)
    z = I.copy()
    for k in range(1, 9):
        z = z + 0.6 * z * (1 - z)
        if k in (1, 2, 4, 8):
            axs[1].plot(I, z, color=ERA[3], lw=3, alpha=0.35 + 0.08 * k)
            axs[1].text(0.08, z[16], f"n={k}", color=INK, fontsize=12)
    axs[1].set_title("Applied n times (α = 0.6)", fontsize=16, color=INK, loc="left")
    for ax in axs:
        ax.set_xlabel("input intensity")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.plot([0, 1], [0, 1], ls=":", color=GRID)
    return savefig(fig, "zerodce_curves")
