import bm3d
import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import plots
from common import OUT, boxed, coffee, psnr, save_crop, save_img, save_results, ssim, to_u8
from deepmodels import load_dncnn, load_zerodce, run_rgb, run_zerodce

BOX = (200, 30, 128, 128)   # dark left region: shows how much each method amplifies noise
FULL_WELL = 3000.0          # photons per pixel at full exposure


def simulate_low_light(gt, seed=3):
    H, W, _ = gt.shape
    lin = gt ** 2.2
    vv, uu = np.mgrid[0:H, 0:W]
    illum = 0.06 * (0.25 + 0.75 * np.exp(-(((uu - 0.8 * W) ** 2) + ((vv - 0.25 * H) ** 2)) / (2 * (0.42 * W) ** 2)))
    rng = np.random.default_rng(seed)
    photons = rng.poisson(lin * illum[..., None] * FULL_WELL) / FULL_WELL
    raw = photons + rng.normal(0, 0.0015, photons.shape)
    return np.clip(raw, 0, 1) ** (1 / 2.2), illum


def from_u8(a):
    return a.astype(np.float64) / 255.0


def he_v(img):
    """Global histogram equalization of the V channel (HSV); hue and saturation are kept."""
    hsv = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2HSV)
    hsv[..., 2] = cv2.equalizeHist(hsv[..., 2])
    return from_u8(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def clahe_l(img, clip=3.0):
    """CLAHE (8 x 8 tiles) on the L channel of CIELAB."""
    lab = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return from_u8(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def gamma(img, g=0.4):
    """Power-law transform s = r^g."""
    return np.clip(img, 0, 1) ** g


def homomorphic_v(img, gl=0.5, gh=1.6, c=1.0, d0=20):
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2HSV)
    v = hsv[..., 2].astype(np.float64)
    z = np.log1p(v * 255)
    Z = np.fft.fftshift(np.fft.fft2(z))
    yy, xx = np.mgrid[0:H, 0:W]
    D2 = (yy - H / 2) ** 2 + (xx - W / 2) ** 2
    Hf = (gh - gl) * (1 - np.exp(-c * D2 / d0 ** 2)) + gl
    s = np.real(np.fft.ifft2(np.fft.ifftshift(Hf * Z)))
    out = np.expm1(s)
    out = np.clip(out - np.percentile(out, 0.5), 0, None)
    out = out / np.percentile(out, 99.5)
    hsv[..., 2] = out.astype(np.float32)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float64), 0, 1)


def msr(img, sigmas=(15, 80, 250)):
    I = img + 1e-3
    R = sum(np.log(I) - np.log(cv2.GaussianBlur(I, (0, 0), s)) for s in sigmas) / len(sigmas)
    out = np.zeros_like(R)
    for ch in range(3):
        lo, hi = np.percentile(R[..., ch], [1, 99])
        out[..., ch] = (R[..., ch] - lo) / (hi - lo)
    return np.clip(out, 0, 1)


def lime(img, alpha=0.15, gam=0.8, eps=1e-3):
    H, W = img.shape[:2]
    T0 = img.max(axis=2)
    n = H * W
    gx = np.diff(T0, axis=1, append=T0[:, -1:])    
    gy = np.diff(T0, axis=0, append=T0[-1:, :])
    wx = (1.0 / (np.abs(gx) + eps)).ravel()
    wy = (1.0 / (np.abs(gy) + eps)).ravel()
    idx = np.arange(n).reshape(H, W)

    def difference_operator(axis):
        a = idx[:, :-1].ravel() if axis == 1 else idx[:-1, :].ravel()
        b = idx[:, 1:].ravel() if axis == 1 else idx[1:, :].ravel()
        m = len(a)
        rows = np.r_[np.arange(m), np.arange(m)]
        return sp.csr_matrix((np.r_[-np.ones(m), np.ones(m)], (rows, np.r_[a, b])), shape=(m, n)), a

    Dx, ax = difference_operator(1)
    Dy, ay = difference_operator(0)
    A = sp.eye(n) + alpha * (Dx.T @ sp.diags(wx[ax]) @ Dx + Dy.T @ sp.diags(wy[ay]) @ Dy)
    T = spl.spsolve(A.tocsc(), T0.ravel()).reshape(H, W)
    T = np.clip(T, 1e-3, 1)
    return np.clip(img / (T[..., None] ** gam), 0, 1), T0, T


def main():
    gt = coffee()                      
    low, illum = simulate_low_light(gt)
    methods, outputs = {}, {}

    def record(name, era, out, note=""):
        m = dict(era=era, psnr=psnr(gt, out), ssim=ssim(gt, out), note=note)
        k = gt.mean() / max(out.mean(), 1e-6)
        m["psnr_gtmean"] = psnr(gt, np.clip(out * k, 0, 1))
        m["mean"] = float(out.mean())
        methods[name] = m
        outputs[name] = out
        np.save(f"{OUT}/enh_{name}.npy", out)
        save_img(f"enh_{name}", out)
        save_crop(f"enh_{name}_crop", out, BOX)
        print(name, m)

    record("low", 0, low, "synthetic: 2-6% of normal light, Poisson + read noise")
    record("low_scaled", 0, np.clip(low * gt.mean() / low.mean(), 0, 1), "input multiplied by one constant (mean matched)")
    record("he", 1, he_v(low), "global HE on V channel")
    record("gamma", 1, gamma(low), "gamma 0.4")
    record("clahe", 1, clahe_l(low), "CLAHE on L, clip 3, 8x8 tiles")
    record("homomorphic", 1, homomorphic_v(low), "gamma_L 0.5, gamma_H 1.6, D0 20")
    record("msr", 2, msr(low), "MSR, sigmas 15/80/250, percentile stretch")
    lime_out, T0, T = lime(low)
    record("lime", 2, lime_out, "LIME re-implementation, alpha 0.15, gamma 0.8")
    record("lime_bm3d", 2, np.clip(bm3d.bm3d_rgb(lime_out, sigma_psd=0.08), 0, 1),
           "LIME then BM3D on RGB, sigma 0.08 (simplified: the LIME paper denoises Y only and blends with T)")
    zout, _ = run_zerodce(load_zerodce(), low)
    record("zerodce", 3, zout, "official Zero-DCE weights (Epoch99)")
    dnc = load_dncnn("dncnn_color_blind.pth", in_nc=3, nb=20)
    record("zerodce_dncnn", 3, run_rgb(dnc, zout), "Zero-DCE then DnCNN colour-blind")

    save_img("enh_gt", gt)
    save_crop("enh_gt_crop", gt, BOX)
    save_img("enh_low_boxed", boxed(low * 3, BOX))   # brightened x3 only to show where the crop is
    save_img("enh_lime_T0", T0)
    save_img("enh_lime_T", T / T.max())
    save_img("enh_illum_true", illum / illum.max())
    save_results("enhance", dict(image="skimage coffee 400x600, synthetic low light", crop=BOX, methods=methods))

    plots.enhancement_histograms(outputs["low"], outputs["he"], outputs["clahe"])
    plots.zerodce_curves()


if __name__ == "__main__":
    main()
