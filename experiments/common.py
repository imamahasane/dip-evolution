
import json
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")  # the experiments only write files; they never open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from skimage import data, img_as_float
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim

from paths import FIGURES, RESULTS

OUT = str(RESULTS)                          # JSON metrics and intermediate .npy arrays
FIG = str(FIGURES)                          # PNG figures
RES_PATH = os.path.join(OUT, "results.json")

INK = "#000000"    
SOFT = "#000000"   
GRID = "#CBD2DC"   
ERA = {1: "#B45309", 2: "#0F766E", 3: "#6D28D9", 4: "#BE123C"}

_FONT = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

plt.rcParams.update({
    "font.family": _FONT, "font.size": 16, "axes.facecolor": "none",
    "figure.facecolor": "none", "savefig.facecolor": "none", "savefig.transparent": True,
    "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": GRID,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "mathtext.fontset": "cm",
})

RNG_SEED = 0


def camera():
    """scikit-image 'camera', 512 x 512 grey, float64 in [0, 1]."""
    return img_as_float(data.camera()).astype(np.float64)


def coffee():
    """scikit-image 'coffee', 400 x 600 RGB, float64 in [0, 1]."""
    return img_as_float(data.coffee()).astype(np.float64)


def add_gauss(x, sigma255, seed=RNG_SEED):
    """Additive white Gaussian noise with standard deviation sigma255 on the 0-255 scale.

    The result is not clipped: this is the noise model the pretrained denoisers were trained on.
    """
    rng = np.random.default_rng(seed)
    return x + rng.normal(0, sigma255 / 255.0, x.shape)


# ----------------------------------------------------------------------------- metrics
def psnr(ref, x):
    """PSNR in dB for images in [0, 1]: 10 log10(1 / MSE). The estimate is clipped to [0, 1] first."""
    return float(_psnr(ref, np.clip(x, 0, 1), data_range=1.0))


def ssim(ref, x):
    """SSIM (Wang et al., 2004) with scikit-image's defaults: a 7 x 7 uniform window.

    The reference implementation uses an 11 x 11 Gaussian window, so values can differ
    slightly from numbers computed with that version. Colour images are scored per channel.
    """
    x = np.clip(x, 0, 1)
    if ref.ndim == 3:
        return float(_ssim(ref, x, data_range=1.0, channel_axis=2))
    return float(_ssim(ref, x, data_range=1.0))


def to_u8(a):
    """float [0, 1] -> uint8 by truncation (OpenCV's median and colour conversions need uint8)."""
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)


def save_img(name, x, scale=None):
    """Save a float [0, 1] image (grey or RGB) as results/figures/<name>.png.

    `scale` enlarges the image by an integer factor with nearest-neighbour sampling, so that
    zoomed crops show the real pixels. Returns the path written.
    """
    x = np.clip(x, 0, 1)
    u8 = (x * 255 + 0.5).astype(np.uint8)
    if scale:
        u8 = cv2.resize(u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if u8.ndim == 3:
        u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    p = os.path.join(FIG, name + ".png")
    cv2.imwrite(p, u8)
    return p


def crop(x, box):
    """box = (row, col, height, width)."""
    r, c, h, w = box
    return x[r:r + h, c:c + w]


def save_crop(name, x, box, size=256):
    """Save the crop `box` of x, enlarged so that its height becomes about `size` pixels."""
    cr = crop(np.clip(x, 0, 1), box)
    f = size // cr.shape[0]
    return save_img(name, cr, scale=f)


def boxed(x, box, color=(232, 163, 61), t=3):
    """RGB copy of x with a rectangle drawn around `box` (the 'zoom here' mark on the slides)."""
    x = np.clip(x, 0, 1)
    rgb = np.dstack([x] * 3) if x.ndim == 2 else x.copy()
    u8 = (rgb * 255).astype(np.uint8).copy()
    r, c, h, w = box
    cv2.rectangle(u8, (c, r), (c + w - 1, r + h - 1), color, t)
    return u8.astype(np.float64) / 255.0


def savefig(fig, name, dpi=200):
    """Save a Matplotlib figure as results/figures/<name>.png with a transparent background."""
    p = os.path.join(FIG, name + ".png")
    fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close(fig)
    return p


def load_results():
    """Contents of results/results.json, or {} if it does not exist yet."""
    if os.path.exists(RES_PATH):
        with open(RES_PATH) as f:
            return json.load(f)
    return {}


def save_results(key, val):
    """Store `val` under `key` in results/results.json, keeping the other keys."""
    r = load_results()
    r[key] = val
    with open(RES_PATH, "w") as f:
        json.dump(r, f, indent=2)


def write_json(name, obj):
    """Write obj to results/<name>.json (used by the steps that keep their own file)."""
    p = os.path.join(OUT, name + ".json")
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)
    return p


class Timer:
    """Wall-clock timer: `with Timer() as t: ...` then read t.dt in seconds."""

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t
