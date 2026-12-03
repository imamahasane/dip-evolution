
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from paths import THIRD_PARTY, weight

torch.set_num_threads(int(os.environ.get("DIP_NUM_THREADS", "2")))


def _load(model, filename, key=None):
    """Load official weights into `model` (strictly) and switch it to inference mode."""
    sd = torch.load(weight(filename), map_location="cpu", weights_only=True)
    if key is not None:
        sd = sd.get(key, sd)
    model.load_state_dict(sd, strict=True)
    return model.eval()


def run_gray(model, x):
    """Apply a 1-channel network to an H x W image."""
    with torch.no_grad():
        t = torch.from_numpy(x.astype(np.float32))[None, None]
        return model(t)[0, 0].numpy().astype(np.float64)


def run_rgb(model, rgb):
    """Apply a 3-channel network to an H x W x 3 image."""
    with torch.no_grad():
        t = torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1)[None]
        return model(t)[0].permute(1, 2, 0).numpy().astype(np.float64)


# --------------------------------------------------------------------------- DnCNN
class DnCNN(nn.Module):

    def __init__(self, in_nc=1, nb=17, nc=64):
        super().__init__()
        layers = [nn.Conv2d(in_nc, nc, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(nb - 2):
            layers += [nn.Conv2d(nc, nc, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(nc, in_nc, 3, padding=1)]
        self.model = nn.Sequential(*layers)

    def forward(self, y):
        return y - self.model(y)


def load_dncnn(weights="dncnn_25.pth", in_nc=1, nb=17):
    """Grey sigma-25 model by default; the colour blind model is ('dncnn_color_blind.pth', 3, 20)."""
    return _load(DnCNN(in_nc=in_nc, nb=nb), weights)


# --------------------------------------------------------------------------- SwinIR
def load_swinir_gray_dn25():
    """SwinIR-M for grey denoising at sigma = 25 (official model file and weights)."""
    sys.path.insert(0, str(THIRD_PARTY))
    try:
        from network_swinir import SwinIR
    except ImportError as e:
        raise ImportError("third_party/network_swinir.py is missing. Run:  python scripts/download_models.py") from e
    m = SwinIR(upscale=1, in_chans=1, img_size=128, window_size=8, img_range=1.,
               depths=[6] * 6, embed_dim=180, num_heads=[6] * 6, mlp_ratio=2,
               upsampler="", resi_connection="1conv")
    return _load(m, "004_grayDN_DFWB_s128w8_SwinIR-M_noise25.pth", key="params")


def run_swinir_gray(model, x, tile=256, overlap=32):

    H, W = x.shape
    out = np.zeros_like(x)
    wgt = np.zeros_like(x)
    step = tile - overlap
    rows = list(range(0, max(H - tile, 0) + 1, step))
    cols = list(range(0, max(W - tile, 0) + 1, step))
    if rows[-1] != H - tile:
        rows.append(H - tile)
    if cols[-1] != W - tile:
        cols.append(W - tile)
    with torch.no_grad():
        for r in rows:
            for c in cols:
                patch = torch.from_numpy(x[r:r + tile, c:c + tile].astype(np.float32))[None, None]
                y = model(patch)[0, 0].numpy()
                out[r:r + tile, c:c + tile] += y
                wgt[r:r + tile, c:c + tile] += 1
    return out / wgt


# --------------------------------------------------------------------------- Zero-DCE
class ZeroDCE(nn.Module):

    def __init__(self, nf=32):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, nf, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(nf * 2, 24, 3, 1, 1)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        for i, a in enumerate(torch.split(r, 3, dim=1)):
            x = x + a * (x * x - x)
            if i == 3:
                mid = x
        return mid, x, r


def load_zerodce():
    return _load(ZeroDCE(), "Epoch99.pth")


def run_zerodce(model, rgb):
    """Enhance an H x W x 3 image; returns (enhanced image, the 24 x H x W curve maps)."""
    with torch.no_grad():
        t = torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1)[None]
        _, out, r = model(t)
        return out[0].permute(1, 2, 0).numpy().astype(np.float64), r[0].numpy()

class RDB(nn.Module):
    """Residual dense block: 5 densely connected convs, output scaled by 0.2 and added to the input."""

    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x


class RRDB(nn.Module):

    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1 = RDB(nf, gc)
        self.rdb2 = RDB(nf, gc)
        self.rdb3 = RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):

    def __init__(self, nb=23, nf=64, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        f = self.conv_first(x)
        f = f + self.conv_body(self.body(f))
        f = self.lrelu(self.conv_up1(F.interpolate(f, scale_factor=2, mode="nearest")))
        f = self.lrelu(self.conv_up2(F.interpolate(f, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(f)))


def load_realesrgan():
    return _load(RRDBNet(), "RealESRGAN_x4plus.pth", key="params_ema")
