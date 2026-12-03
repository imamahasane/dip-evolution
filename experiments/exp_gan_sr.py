import cv2
import numpy as np
import torch
from skimage import data, img_as_float

from common import psnr, save_img, ssim, write_json
from deepmodels import load_realesrgan


def main():
    net = load_realesrgan()
    res = {}
    for nm, hr in [("page", img_as_float(data.page())[:184, :376]), ("coins", img_as_float(data.coins())[:300, :384])]:
        H, W = hr.shape
        H, W = H // 4 * 4, W // 4 * 4
        hr = hr[:H, :W]
        lr = cv2.resize(hr, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        bic = np.clip(cv2.resize(lr, (W, H), interpolation=cv2.INTER_CUBIC), 0, 1)
        with torch.no_grad():
            t = torch.from_numpy(np.dstack([lr] * 3).astype(np.float32)).permute(2, 0, 1)[None]
            sr = net(t)[0].mean(0).clamp(0, 1).numpy().astype(np.float64)
        res[nm] = dict(bicubic=dict(psnr=psnr(hr, bic), ssim=ssim(hr, bic)),
                       realesrgan=dict(psnr=psnr(hr, sr), ssim=ssim(hr, sr)))
        save_img(f"gan_{nm}_hr", hr)
        save_img(f"gan_{nm}_lr", cv2.resize(lr, (W, H), interpolation=cv2.INTER_NEAREST))
        save_img(f"gan_{nm}_bicubic", bic)
        save_img(f"gan_{nm}_esrgan", sr)
        if nm == "page":                  # slide 48 shows only the top 64 rows (the heading line)
            for k, img in (("hr", hr), ("bicubic", bic), ("esrgan", sr)):
                save_img(f"gan_page_{k}_top", img[:64])
        print(nm, res[nm])
    write_json("results_gan", res)


if __name__ == "__main__":
    main()
