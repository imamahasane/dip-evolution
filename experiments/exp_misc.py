import os
import sys

import bm3d
import cv2
import maxflow
import numpy as np
import pywt
import torch
from skimage import data, img_as_float
from skimage.filters import apply_hysteresis_threshold, threshold_niblack, threshold_otsu, threshold_sauvola
from skimage.segmentation import chan_vese, inverse_gaussian_gradient, morphological_geodesic_active_contour

import plots
from common import FIG, OUT, add_gauss, camera, coffee, crop, psnr, save_crop, save_img, write_json
from deepmodels import load_dncnn, load_swinir_gray_dn25, run_gray, run_swinir_gray  # also sets torch's thread count
from paths import weight

REF_PIXEL = (300, 268)   

def measure(x, y, res):
    """Slide 9: sampling (64 x 64), quantisation (3 bits), photon shot noise, and the noise histogram."""
    small = cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)
    save_img("meas_sampled", cv2.resize(small, (512, 512), interpolation=cv2.INTER_NEAREST))
    save_img("meas_quant3bit", np.round(x * 7) / 7)          # 8 grey levels = 3 bits
    rng = np.random.default_rng(5)
    for peak in (200, 20):                                    # mean photon count at the brightest pixels
        save_img(f"meas_photons{peak}", rng.poisson(x * peak) / peak)
    save_img("meas_clean", x)
    plots.noise_histogram(x, y)


def fft(x, y, res):
    F = np.fft.fftshift(np.fft.fft2(x))
    mag = np.log1p(np.abs(F))
    save_img("fft_cam_spectrum", mag / mag.max())
    cg = cv2.cvtColor((coffee() * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)[:, 100:500] / 255.0
    cg = cv2.resize(cg, (512, 512), interpolation=cv2.INTER_AREA)
    save_img("fft_coffee_gray", cg)
    A, B = np.fft.fft2(x), np.fft.fft2(cg)
    swap1 = np.real(np.fft.ifft2(np.abs(B) * np.exp(1j * np.angle(A))))  # coffee magnitude + camera phase
    swap2 = np.real(np.fft.ifft2(np.abs(A) * np.exp(1j * np.angle(B))))  # camera magnitude + coffee phase

    def stretch(a):
        return (a - np.percentile(a, 0.5)) / (np.percentile(a, 99.5) - np.percentile(a, 0.5))

    save_img("fft_magB_phaseA", stretch(swap1))
    save_img("fft_magA_phaseB", stretch(swap2))
    yy, xx = np.mgrid[0:512, 0:512]
    D = np.sqrt((yy - 256) ** 2 + (xx - 256) ** 2)   # distance from zero frequency, in frequency samples
    D0 = 30
    for nm, Hf in [("ideal", (D <= D0).astype(float)), ("gauss", np.exp(-D ** 2 / (2 * D0 ** 2)))]:
        out = np.real(np.fft.ifft2(np.fft.ifftshift(F * Hf)))
        save_img(f"fft_lpf_{nm}", out)
        save_img(f"fft_mask_{nm}", Hf)
        save_crop(f"fft_lpf_{nm}_crop", out, (60, 190, 128, 128))
    res["fft"] = dict(D0=D0)


def non_max_suppression(mag, ang):
    nms = np.zeros_like(mag)
    q = (np.round(ang / 45) % 4).astype(int)
    for k, (dr, dc) in {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}.items():
        a = np.roll(mag, (dr, dc), (0, 1))
        b = np.roll(mag, (-dr, -dc), (0, 1))
        keep = (q == k) & (mag >= a) & (mag >= b)
        nms[keep] = mag[keep]
    return nms


def canny(x, y, res):
    g = cv2.GaussianBlur(x, (0, 0), 1.6)
    save_img("canny_1_smooth", g)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180
    save_img("canny_2_gradient", np.clip(mag / np.percentile(mag, 99.5), 0, 1))
    nms = non_max_suppression(mag, ang)
    save_img("canny_3_nms", np.clip(nms / np.percentile(mag, 99.5), 0, 1))
    hi = np.percentile(nms[nms > 0], 85)    # high threshold: 85th percentile of the thinned edges
    lo = hi * 0.4
    strong = nms >= hi
    weak = (nms >= lo) & ~strong
    vis = np.zeros(x.shape + (3,))
    vis[strong] = [1, 1, 1]
    vis[weak] = [0.91, 0.64, 0.24]
    save_img("canny_4a_double", vis)
    edges = apply_hysteresis_threshold(nms, lo, hi)
    save_img("canny_4_hysteresis", edges.astype(float))
    res["canny"] = dict(sigma=1.6, high_pct=85, low_ratio=0.4)


def thresh(x, y, res):
    page = img_as_float(data.page())
    save_img("thr_page", page)
    save_img("thr_page_otsu", (page > threshold_otsu(page)).astype(float))
    save_img("thr_page_sauvola", (page > threshold_sauvola(page, window_size=25, k=0.2)).astype(float))
    save_img("thr_page_niblack", (page > threshold_niblack(page, window_size=25, k=-0.2)).astype(float))
    coins = img_as_float(data.coins())
    save_img("seg_coins", coins)
    rng = np.random.default_rng(7)
    cn = np.clip(coins + rng.normal(0, 0.12, coins.shape), 0, 1)
    save_img("seg_coins_noisy", cn)
    t = threshold_otsu(cn)
    otsu = cn > t
    save_img("seg_coins_otsu", otsu.astype(float))

    m1, m2 = cn[~otsu].mean(), cn[otsu].mean()
    lam = 0.6
    gph = maxflow.Graph[float]()
    ids = gph.add_grid_nodes(cn.shape)
    gph.add_grid_edges(ids, lam * 0.25)
    gph.add_grid_tedges(ids, (cn - m1) ** 2, (cn - m2) ** 2)
    gph.maxflow()
    gc = ~gph.get_grid_segments(ids)
    save_img("seg_coins_graphcut", gc.astype(float))

    cv = chan_vese(cn, mu=0.25, lambda1=1, lambda2=1, tol=1e-3, max_num_iter=300)
    if cv.mean() > 0.5:
        cv = ~cv
    save_img("seg_coins_chanvese", cv.astype(float))

    gimg = inverse_gaussian_gradient(coins, alpha=100, sigma=2)
    ls0 = np.zeros(coins.shape, bool)
    ls0[10:-10, 10:-10] = True
    for it in (0, 60, 230):
        ls = ls0 if it == 0 else morphological_geodesic_active_contour(
            gimg, it, init_level_set=ls0, smoothing=1, balloon=-1, threshold=0.69)
        edge = cv2.morphologyEx(ls.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        rgb = np.dstack([coins] * 3)
        rgb[edge] = [0.25, 0.72, 0.69]
        save_img(f"seg_contour_{it}", rgb)
    res["seg"] = dict(otsu_threshold=float(t), graphcut_lambda=lam)

def wavelet(x, y, res):
    c = pywt.wavedec2(x, "haar", level=2)
    arr, _ = pywt.coeffs_to_array([c[0] / np.abs(c[0]).max()] +
                                  [tuple(np.abs(d) / np.abs(d).max() * 4 for d in lvl) for lvl in c[1:]])
    save_img("wav_decomp", np.clip(arr, 0, 1))
    plots.wavelet_histogram(x)


def nlm(x, y, res):
    r0, c0 = REF_PIXEL
    P, S = 3, 60
    h = 0.6 * 25 / 255
    sig = 25 / 255
    pad = np.pad(y, P + S, mode="reflect")
    ref = pad[r0 + S:r0 + S + 2 * P + 1, c0 + S:c0 + S + 2 * P + 1]
    Wm = np.zeros((2 * S + 1, 2 * S + 1))
    for dr in range(-S, S + 1):
        for dc in range(-S, S + 1):
            pt = pad[r0 + S + dr:r0 + S + dr + 2 * P + 1, c0 + S + dc:c0 + S + dc + 2 * P + 1]
            d2 = ((ref - pt) ** 2).mean()
            Wm[dr + S, dc + S] = np.exp(-max(d2 - 2 * sig ** 2, 0) / h ** 2)
    win = y[r0 - S:r0 + S + 1, c0 - S:c0 + S + 1]
    a = np.clip(Wm / np.sort(Wm.ravel())[-2], 0, 1) ** 0.35   # normalise by the largest weight other than the pixel itself
    rgb = np.dstack([np.clip(win, 0, 1) * 0.55] * 3)
    over = rgb * (1 - a[..., None]) + a[..., None] * np.array([1.0, 0.85, 0.35])
    over[S - 2:S + 3, S - 2:S + 3] = [0.25, 0.72, 0.69]          # the reference pixel (teal)
    save_img("nlm_window", np.clip(win, 0, 1), scale=4)
    save_img("nlm_weights", over, scale=4)
    res["nlm_map"] = dict(ref=[r0, c0], patch=2 * P + 1, window=2 * S + 1)


def bm3d_groups(x, y, res):
    den_path = os.path.join(OUT, "den_bm3d.npy")
    if not os.path.exists(den_path):
        sys.exit(f"{den_path} is missing. Run the denoising step first:  python experiments/run_all.py --steps denoise bm3d")
    r0, c0 = REF_PIXEL
    B, S = 8, 19
    ref = y[r0:r0 + B, c0:c0 + B]
    cands = []
    for dr in range(-S, S + 1):
        for dc in range(-S, S + 1):
            r, c = r0 + dr, c0 + dc
            cands.append((((y[r:r + B, c:c + B] - ref) ** 2).mean(), r, c))
    cands.sort()
    top = cands[:16]                     # includes the reference block itself (distance 0)
    reg = (r0 - S - 4, c0 - S - 4, 2 * S + B + 8, 2 * S + B + 8)
    area = np.dstack([crop(np.clip(y, 0, 1), reg)] * 3).copy()
    Z = 8
    u8 = cv2.resize((area * 255).astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST).copy()
    for i, (_, r, c) in list(enumerate(top))[::-1]:
        col = (63, 184, 175) if i else (232, 163, 61)     # teal matches, orange reference
        p0 = ((c - reg[1]) * Z, (r - reg[0]) * Z)
        p1 = ((c - reg[1] + B) * Z - 1, (r - reg[0] + B) * Z - 1)
        cv2.rectangle(u8, p0, p1, col, 3 if i else 6)
    cv2.imwrite(f"{FIG}/bm3d_matches.png", u8[..., ::-1])
    den = np.load(den_path)
    strip_n = np.hstack([np.pad(np.clip(y[r:r + B, c:c + B], 0, 1), 1, constant_values=0.1) for _, r, c in top])
    strip_d = np.hstack([np.pad(np.clip(den[r:r + B, c:c + B], 0, 1), 1, constant_values=0.1) for _, r, c in top])
    save_img("bm3d_group_noisy", strip_n, scale=10)
    save_img("bm3d_group_denoised", strip_d, scale=10)
    res["bm3d_group"] = dict(ref=[r0, c0], block=B, search=2 * S + 1, n=16)

def cnn(x, y, res):
    dn = load_dncnn("dncnn_25.pth")
    w = dn.model[0].weight.detach().numpy()[:, 0]          # 64 x 3 x 3 learned kernels
    tiles = []
    for k in w:
        k = (k - k.min()) / (k.max() - k.min() + 1e-9)
        tiles.append(np.pad(cv2.resize(k, (36, 36), interpolation=cv2.INTER_NEAREST), 3, constant_values=0.08))
    mosaic = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, 64, 8)])
    save_img("cnn_kernels", mosaic, scale=2)
    hand = {"sobel_x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
            "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
            "gauss": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)}
    for nm, k in hand.items():
        k = (k - k.min()) / (k.max() - k.min())
        save_img(f"kernel_{nm}", cv2.resize(k, (120, 120), interpolation=cv2.INTER_NEAREST))
    with torch.no_grad():
        f1 = torch.relu(dn.model[0](torch.from_numpy(y.astype(np.float32))[None, None]))[0].numpy()
    act = f1.reshape(64, -1).std(1)
    pick = np.argsort(-act)[:8]                             # the 8 most active feature maps
    fm = [np.pad(cv2.resize(f1[i] / (np.percentile(f1[i], 99.5) + 1e-9), (200, 200), interpolation=cv2.INTER_AREA),
                 4, constant_values=0.0) for i in pick]
    save_img("cnn_featuremaps", np.clip(np.vstack([np.hstack(fm[:4]), np.hstack(fm[4:])]), 0, 1))


def ddpm_schedule(T=1000, beta_start=1e-4, beta_end=0.02):
    beta = np.linspace(beta_start, beta_end, T)
    return beta, np.cumprod(1 - beta)


def diffusion(x, y, res):
    T = 1000
    _, abar = ddpm_schedule(T)
    x0 = x * 2 - 1                                          
    eps = np.random.default_rng(11).normal(size=x.shape)
    for t in (0, 50, 150, 300, 600, 999):
        xt = x0 if t == 0 else np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps
        save_img(f"diff_t{t}", np.clip((xt + 1) / 2, 0, 1))
    res["diffusion"] = dict(T=T, beta=[1e-4, 0.02], abar={str(t): float(abar[t]) for t in (50, 150, 300, 600, 999)})


def halluc(x, y, res):
    page = img_as_float(data.page())
    pn = add_gauss(page, 60, seed=4)
    dn = load_dncnn("dncnn_25.pth")
    sw = load_swinir_gray_dn25()
    H, W = page.shape
    Hp, Wp = (H // 8) * 8, (W // 8) * 8
    outs = {"noisy": pn, "dncnn25": run_gray(dn, pn),
            "swinir25": run_swinir_gray(sw, pn[:Hp, :Wp], tile=128, overlap=16),
            "bm3d": bm3d.bm3d(pn, sigma_psd=60 / 255)}
    box = (20, 300, 64, 128)
    r = {}
    for k, v in outs.items():
        v = np.clip(v, 0, 1)
        save_img(f"hal_{k}", v)
        save_img(f"hal_{k}_crop", crop(v, box), scale=4)
        r[k] = psnr(page[:v.shape[0], :v.shape[1]], v)
    save_img("hal_clean", page)
    save_img("hal_clean_crop", crop(page, box), scale=4)
    res["halluc_page_sigma60"] = dict(psnr=r, crop=box)


def sam(x, y, res):
    from segment_anything import SamPredictor, sam_model_registry
    model = sam_model_registry["vit_b"](checkpoint=weight("sam_vit_b_01ec64.pth"))
    pr = SamPredictor(model)
    out = {}
    # (name, image, click as (row, col))
    for nm, img, pt in [("cat", img_as_float(data.chelsea()), (150, 230)),
                        ("coffee", coffee(), (170, 300)),
                        ("coins", np.dstack([img_as_float(data.coins())] * 3), (190, 150)),
                        ("retina", img_as_float(data.retina())[::3, ::3], (219, 83))]:
        u8 = (img * 255).astype(np.uint8)
        pr.set_image(u8)
        masks, scores, _ = pr.predict(point_coords=np.array([[pt[1], pt[0]]]),   # SAM expects (x, y)
                                      point_labels=np.array([1]), multimask_output=True)
        k = int(np.argmax(scores))                                               # keep the most confident mask
        m = masks[k]
        rgb = img.copy()
        rgb[m] = 0.5 * rgb[m] + 0.5 * np.array([1.0, 0.42, 0.55])
        edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        rgb[edge] = [1, 1, 1]
        cv2.circle(rgb, (pt[1], pt[0]), 7, (0.1, 0.1, 0.1), -1)
        cv2.circle(rgb, (pt[1], pt[0]), 5, (0.25, 0.72, 0.69), -1)
        save_img(f"sam_{nm}", img)
        save_img(f"sam_{nm}_mask", rgb)
        gray = img.mean(2)
        save_img(f"sam_{nm}_otsu", (gray > threshold_otsu(gray)).astype(float))
        out[nm] = dict(point=pt, score=float(scores[k]), all_scores=[float(s) for s in scores])
    res["sam_vit_b"] = out


PARTS = {"measure": measure, "fft": fft, "canny": canny, "thresh": thresh, "wavelet": wavelet, "nlm": nlm,
         "bm3d": bm3d_groups, "cnn": cnn, "diffusion": diffusion, "halluc": halluc, "sam": sam}


def main(argv):
    part = argv[1] if len(argv) > 1 else "all"
    if part != "all" and part not in PARTS:
        sys.exit(f"Unknown part '{part}'. Choose one of: all, {', '.join(PARTS)}")
    x = camera()
    y = add_gauss(x, 25)
    res = {}
    for name in (PARTS if part == "all" else [part]):
        PARTS[name](x, y, res)
    if res:
        write_json(f"results_misc_{part}", res)
    print(res)


if __name__ == "__main__":
    main(sys.argv)
