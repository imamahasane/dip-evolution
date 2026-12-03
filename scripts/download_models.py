"""Download the official pretrained weights (and the SwinIR model file) used in the experiments.

Nothing here is re-hosted: every file comes from its authors' own release, and each
download is checked against the SHA-256 of the exact file used for the results in this repo.

    python scripts/download_models.py              # everything (about 570 MB)
    python scripts/download_models.py --light      # only what the demos and classical figures need (~5 MB)
    python scripts/download_models.py --only dncnn_25 zerodce

If a download breaks off, the partial file is kept as <name>.part and the next run resumes it.
"""
import argparse
import hashlib
import http.client
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name: (url, destination, sha256, size in MB, licence, used for)
FILES = {
    "dncnn_25": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_25.pth",
        "weights/dncnn_25.pth",
        "0451a70de9b672ae037270498fbb1c17a1c1c4403785df586ff65df5b858e5b0", 2.2, "MIT (KAIR)",
        "DnCNN, gray, sigma 25: denoising (Era 3), demo 2"),
    "dncnn_color_blind": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_color_blind.pth",
        "weights/dncnn_color_blind.pth",
        "dfe11a6b703304df82cdf236f431fc6492766c7b9119d97e943edeb392c710a3", 2.7, "MIT (KAIR)",
        "DnCNN, colour, blind: denoising after Zero-DCE"),
    "zerodce": (
        "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/master/Zero-DCE_code/snapshots/Epoch99.pth",
        "weights/Epoch99.pth",
        "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612", 0.3, "no licence file upstream; not re-hosted",
        "Zero-DCE: low-light enhancement (Era 3)"),
    "swinir_code": (
        "https://raw.githubusercontent.com/JingyunLiang/SwinIR/main/models/network_swinir.py",
        "third_party/network_swinir.py",
        "9e143898679ebeebc5d2fc94ad1b89c38aa4a4d43da4e0fcba0f93e476994913", 0.04, "Apache-2.0 (SwinIR)",
        "SwinIR model definition"),
    "swinir": (
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/004_grayDN_DFWB_s128w8_SwinIR-M_noise25.pth",
        "weights/004_grayDN_DFWB_s128w8_SwinIR-M_noise25.pth",
        "b8aa38b201e79c80d6ed89c08bb68c4668f85e937120e466594de898965a1ad2", 123, "Apache-2.0 (SwinIR)",
        "SwinIR-M, gray, sigma 25: denoising (Era 4)"),
    "realesrgan": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "weights/RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1", 67, "BSD-3-Clause (Real-ESRGAN)",
        "Real-ESRGAN x4: GAN super-resolution and the invented-detail case"),
    "sam_vit_b": (
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "weights/sam_vit_b_01ec64.pth",
        "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912", 375, "Apache-2.0 (Segment Anything)",
        "SAM ViT-B: promptable segmentation (Era 4)"),
}
LIGHT = ["dncnn_25", "dncnn_color_blind", "zerodce"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, tmp: Path, timeout: float = 60) -> None:
    """Download url into tmp. If tmp already holds the start of the file, ask only for the rest.

    Raises OSError (network errors, a stalled connection, a full disk) or http.client.HTTPException;
    in every case tmp keeps the bytes received so far, so that the next call can resume.
    """
    have = tmp.stat().st_size if tmp.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:      # nothing left to send: tmp is already complete
            return
        raise
    with response:
        resumed = have > 0 and response.status == 206     # 200 means the server sent the whole file
        length = response.headers.get("Content-Length")
        received = 0
        with open(tmp, "ab" if resumed else "wb") as f:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                f.write(chunk)
                received += len(chunk)
    if length is not None and received < int(length):
        raise urllib.error.ContentTooShortError(
            f"connection closed after {received} of {int(length)} bytes", None)


def fetch(name: str) -> bool:
    """Download one file unless an identical copy is already there. Returns True if its checksum matches."""
    url, dest, digest, size_mb, licence, _ = FILES[name]
    path = ROOT / dest
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha256(path) == digest:
        print(f"  ok      {dest}")
        return True
    tmp = path.with_suffix(path.suffix + ".part")
    resuming = tmp.exists() and tmp.stat().st_size > 0
    if resuming:
        print(f"  resume  {dest}  ({tmp.stat().st_size / 2**20:.1f} of {size_mb:g} MB already here)", flush=True)
    else:
        print(f"  get     {dest}  ({size_mb:g} MB, {licence})", flush=True)
    try:
        download(url, tmp)
    except (OSError, http.client.HTTPException) as e:   # network and HTTP errors, stalls, full disk
        print(f"  FAILED  {dest}: {e}\n          run this script again to resume, or download it by hand from {url}")
        return False
    got = sha256(tmp)
    if got != digest and resuming:
        # The kept part may not belong to the current upstream file: start again from scratch next time.
        tmp.unlink()
        print(f"  FAILED  {dest}: checksum differs after resuming a partial download; "
              f"the partial file was deleted, run this script again")
        return False
    tmp.replace(path)
    if got != digest:
        # Kept, so that the code still runs, but the numbers may not match the slides exactly.
        print(f"  WARNING {dest}: checksum differs from the file used in this repo "
              f"(upstream may have changed it). Results can differ slightly.")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--light", action="store_true", help="only the small files needed for the demos")
    ap.add_argument("--only", nargs="+", choices=sorted(FILES), help="download only these files")
    ap.add_argument("--list", action="store_true", help="list the files and exit")
    a = ap.parse_args()
    if a.list:
        for k, (url, dest, _, mb, lic, use) in FILES.items():
            print(f"{k:18s} {mb:>6g} MB  {lic:32s} {use}")
        return
    names = a.only or (LIGHT if a.light else list(FILES))
    print(f"Downloading {len(names)} file(s) into {ROOT}")
    ok = all([fetch(n) for n in names])
    print("Done." if ok else "Done, with problems listed above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
