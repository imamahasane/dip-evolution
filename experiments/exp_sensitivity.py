import cv2
import numpy as np
from skimage.restoration import denoise_nl_means

from common import add_gauss, camera, psnr, ssim, write_json

SIG = 25


def main():
    x = camera()
    y = add_gauss(x, SIG)            
    s = SIG / 255
    res = {"image": "skimage camera 512x512", "sigma": SIG}

    bilateral = {}
    for p in [0.12, 0.15, 0.18, 0.2, 0.25, 0.3, 0.4]:
        out = cv2.bilateralFilter(y.astype(np.float32), 9, p, 3).astype(np.float64)
        bilateral[str(p)] = dict(psnr=psnr(x, out), ssim=ssim(x, out))
    res["bilateral_sigma_r"] = dict(fixed="d=9, sigma_s=3", reference_grid=[0.06, 0.08, 0.1, 0.12, 0.15], values=bilateral)

    nlm = {}
    for h in [0.3, 0.4, 0.5, 0.6, 0.8]:
        out = denoise_nl_means(y, h=h * s, sigma=s, patch_size=7, patch_distance=10, fast_mode=True)
        nlm[str(h)] = dict(psnr=psnr(x, out), ssim=ssim(x, out))
    res["nlm_h_over_sigma"] = dict(fixed="7x7 patches, 21x21 search, fast mode", reference_grid=[0.6, 0.8, 1.0], values=nlm)

    for key in ("bilateral_sigma_r", "nlm_h_over_sigma"):
        vals = res[key]["values"]
        best = max(vals, key=lambda k: vals[k]["psnr"])
        res[key]["best"] = best
        print(key, {k: round(v["psnr"], 2) for k, v in vals.items()}, "best:", best)
    write_json("results_sensitivity", res)


if __name__ == "__main__":
    main()
