import bm3d
import cv2
import numpy as np
import torch
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle, denoise_wavelet

from common import (OUT, Timer, add_gauss, boxed, camera, psnr, save_crop, save_img, save_results, ssim,
                    to_u8)
from deepmodels import load_dncnn, load_swinir_gray_dn25, run_gray, run_swinir_gray

SIG = 25                     
BOX = (60, 190, 128, 128)    
BOX_IMPULSE = (250, 200, 128, 128)  

_lpips_model = None


def lpips_distance(ref, z):
    global _lpips_model
    if _lpips_model is None:
        import lpips
        _lpips_model = lpips.LPIPS(net="alex", verbose=False)

    def t(a):
        return torch.from_numpy(np.clip(a, 0, 1).astype(np.float32))[None, None].repeat(1, 3, 1, 1) * 2 - 1

    with torch.no_grad():
        return float(_lpips_model(t(ref), t(z)))


def best_param(fn, grid, ref):
    return max((psnr(ref, fn(p)), p) for p in grid)[1]


def grid_note(value, grid):
    return " (at the edge of the grid)" if value in (min(grid), max(grid)) else ""


def median_u8(img, k):
    """k x k median filter. OpenCV needs uint8 for k > 5, so the input is quantised first."""
    return cv2.medianBlur(to_u8(img), k) / 255.0


def main():
    x = camera()
    y = add_gauss(x, SIG)
    methods, outputs = {}, {}

    def run(name, era, fn, note=""):
        with Timer() as t:
            out = fn()
        methods[name] = dict(era=era, psnr=psnr(x, out), ssim=ssim(x, out), lpips=lpips_distance(x, out),
                             seconds=round(t.dt, 3), note=note)
        outputs[name] = out
        np.save(f"{OUT}/den_{name}.npy", out)
        save_img(f"den_{name}", out)
        save_crop(f"den_{name}_crop", out, BOX)
        print(name, methods[name])
        return out

    # Era 1: hand-designed filters
    g_grid = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
    gs = best_param(lambda s: cv2.GaussianBlur(y, (0, 0), s), g_grid, x)
    run("gaussian", 1, lambda: cv2.GaussianBlur(y, (0, 0), gs), f"sigma={gs} px (best PSNR of a grid)")
    m_grid = [3, 5, 7]
    ms = best_param(lambda k: median_u8(y, k), m_grid, x)
    run("median", 1, lambda: median_u8(y, ms), f"{ms}x{ms} window (best PSNR of a grid)")
    run("noisy", 0, lambda: y.copy(), "input: Gaussian noise sigma=25/255")

    # Era 2: explicit priors
    b_grid = [0.06, 0.08, 0.1, 0.12, 0.15]
    bp = best_param(lambda p: cv2.bilateralFilter(y.astype(np.float32), 9, p, 3).astype(np.float64), b_grid, x)
    run("bilateral", 2, lambda: cv2.bilateralFilter(y.astype(np.float32), 9, bp, 3).astype(np.float64),
        f"d=9, sigma_r={bp}, sigma_s=3" + grid_note(bp, b_grid))
    t_grid = [0.06, 0.08, 0.1, 0.12, 0.15]
    tw = best_param(lambda w: denoise_tv_chambolle(y, weight=w), t_grid, x)
    run("tv", 2, lambda: denoise_tv_chambolle(y, weight=tw), f"Chambolle TV, weight={tw}" + grid_note(tw, t_grid))
    run("wavelet", 2, lambda: denoise_wavelet(y, sigma=SIG / 255, method="BayesShrink", mode="soft", rescale_sigma=True),
        "BayesShrink, soft threshold")
    s_est = SIG / 255

    def nlm(h):
        return denoise_nl_means(y, h=h * s_est, sigma=s_est, patch_size=7, patch_distance=10, fast_mode=True)

    h_grid = [0.6, 0.8, 1.0]
    nh = best_param(nlm, h_grid, x)
    run("nlm", 2, lambda: nlm(nh), f"7x7 patches, 21x21 search, h={nh}*sigma" + grid_note(nh, h_grid))
    run("bm3d", 2, lambda: bm3d.bm3d(y, sigma_psd=SIG / 255), "reference implementation (pip bm3d), true sigma given")

    # Era 3 and 4: learned priors (official weights, sigma = 25)
    dn = load_dncnn("dncnn_25.pth")
    run("dncnn", 3, lambda: run_gray(dn, y), "official KAIR weights, sigma=25 model")
    sw = load_swinir_gray_dn25()
    run("swinir", 4, lambda: run_swinir_gray(sw, y), "official SwinIR-M weights, gray sigma=25, tiled 256")

    save_results("denoise_s25", dict(image="skimage camera 512x512", sigma=SIG, crop=BOX, methods=methods))
    save_img("den_clean", x)
    save_crop("den_clean_crop", x, BOX)
    save_img("den_noisy_boxed", boxed(y, BOX))
    save_img("den_clean_boxed", boxed(x, BOX))
    # DnCNN's estimate of the noise (its residual), shown with mid-grey = 0
    save_img("dncnn_residual", (y - outputs["dncnn"]) * 2 + 0.5)

    # ---- failure case: noise level outside the networks' training distribution (slide 36)
    y50 = add_gauss(x, 50, seed=1)
    fail = {}
    for name, fn in [("noisy", lambda: y50),
                     ("bm3d_sigma50", lambda: bm3d.bm3d(y50, sigma_psd=50 / 255)),
                     ("dncnn_trained25", lambda: run_gray(dn, y50)),
                     ("swinir_trained25", lambda: run_swinir_gray(sw, y50))]:
        out = fn()
        fail[name] = dict(psnr=psnr(x, out), ssim=ssim(x, out))
        save_img(f"fail50_{name}", out)
        save_crop(f"fail50_{name}_crop", out, BOX)
        print("sigma50", name, fail[name])
    save_results("denoise_s50_shift", fail)

    rng = np.random.default_rng(2)
    sp = x.copy()
    m = rng.random(x.shape)
    sp[m < 0.05] = 0      
    sp[m > 0.95] = 1      
    mean3 = cv2.blur(sp, (3, 3))
    med3 = median_u8(sp, 3)
    imp = dict(noisy=psnr(x, sp), mean3=psnr(x, mean3), median3=psnr(x, med3))
    for n, a in [("sp_noisy", sp), ("sp_mean3", mean3), ("sp_median3", med3)]:
        save_img(n, a)
        save_crop(n + "_crop", a, BOX_IMPULSE)
    save_img("sp_noisy_boxed", boxed(sp, BOX_IMPULSE))
    save_results("impulse", dict(density=0.10, crop=BOX_IMPULSE, psnr=imp))
    print("impulse", imp)


if __name__ == "__main__":
    main()
