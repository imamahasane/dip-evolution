<div align="center">

# The Evolution of Digital Image Processing

### From Classical Mathematical Algorithms to AI-Driven Visual Intelligence

**Ahasan Md Imam** · PhD student, Computer Science · Chongqing University

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-black.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20ready-black.svg)

<img src="docs/images/banner_four_eras.png" alt="The same noisy photo restored by a Gaussian filter, BM3D, DnCNN and SwinIR" width="100%">

</div>

This repository contains the code, results, animations and slides of a research presentation on sixty years of digital image processing. It follows three problems from the course (**denoising**, **low-light enhancement** and **segmentation / edges**) through four eras of methods, from a 1960s Gaussian filter to 2023's Segment Anything. Every experimental number and figure in the talk is produced by the code here, on public sample images, with the authors' official pretrained weights; numbers quoted from papers are cited on the slides.

---

## Contents

- [The idea in one equation](#the-idea-in-one-equation)
- [Four eras](#four-eras)
- [Key results](#key-results)
- [Animations](#animations)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Reproduce every result](#reproduce-every-result)
- [Tests](#tests)
- [Pretrained models](#pretrained-models)
- [Presentation and speaker script](#presentation-and-speaker-script)
- [Limitations](#limitations)
- [References](#references)
- [Citation](#citation)
- [License](#license)

---

## The idea in one equation

Every restoration method in this talk, from a 1960s filter to a 2023 diffusion model, solves the same inverse problem. The camera sees a blurred, noisy version $y$ of the true scene $x$:

$$
y = Ax + n, \qquad \hat{x} = \arg\min_x \; \tfrac{1}{2}\,\lVert y - Ax \rVert_2^2 + \lambda\, R(x)
$$

The first term asks the answer to agree with the measurement. The second term, the **prior** $R(x)$, says what real images look like. The four eras differ in only one thing: **where the prior comes from**.

## Four eras

| Era | Years | Where the prior lives | Examples in this repo |
|---|---|---|---|
| **1 · Hand-designed operators** | 1960s–1990 | Hidden inside a hand-made filter, curve or threshold | Gaussian, median, histogram equalization, CLAHE, homomorphic filtering, Canny, Otsu, Sauvola |
| **2 · Models and optimization** | ~1987–2012 | Written down as explicit mathematics | Total variation, bilateral, wavelet shrinkage, non-local means, BM3D, Retinex/LIME, graph cuts, active contours |
| **3 · Deep learning** | 2012–2019 | Learned from pairs of degraded and clean images | DnCNN, Zero-DCE, Real-ESRGAN (GAN) |
| **4 · Foundation and generative models** | 2020–today | Learned at scale: attention, diffusion, billions of examples | SwinIR, DDPM forward process, Segment Anything (SAM) |

The era boundaries are the author's framing for this talk; the eras overlap rather than replace each other.

## Key results

These are illustrations of how the eras behave on one image each, not a benchmark. The exact protocol, every parameter and the known simplifications are in [`docs/methodology.md`](docs/methodology.md).

### Denoising: one image, every era

Grey `camera` image (512 × 512) from scikit-image, additive Gaussian noise σ = 25/255, one fixed noise sample. Classical parameters were chosen by best PSNR on this image. CPU time from one run on a shared 2-core machine.

| Era | Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | CPU (s) |
|---|---|---:|---:|---:|---:|
| – | Noisy input | 20.59 | 0.301 | 0.646 | – |
| 1 | Gaussian filter (σ = 1.0 px) | 27.34 | 0.638 | 0.462 | 0.001 |
| 1 | Median 5 × 5 | 26.32 | 0.611 | 0.416 | 0.001 |
| 2 | Bilateral (σ_r = 0.15)¹ | 26.88 | 0.572 | 0.398 | 0.009 |
| 2 | Wavelet (BayesShrink) | 27.00 | 0.633 | 0.397 | 0.008 |
| 2 | Total variation (Chambolle) | 28.86 | 0.763 | 0.303 | 0.34 |
| 2 | Non-local means | 29.13 | 0.772 | 0.223 | 0.60 |
| 2 | BM3D | 29.92 | 0.808 | 0.212 | 13.1 |
| 3 | DnCNN (official weights, σ = 25) | 30.33 | 0.832 | 0.160 | 3.1 |
| 4 | SwinIR-M (official weights, σ = 25) | **30.74** | **0.850** | **0.114** | 244 |

¹ The bilateral filter's search grid stopped at σ_r = 0.15. On a wider grid it reaches **28.12 dB / SSIM 0.700** at σ_r = 0.25, better than every Era 1 filter ([`results/results_sensitivity.json`](results/results_sensitivity.json)). The table keeps the value shown on the slides.

The metrics agree from total variation upwards, but not among the simple filters: PSNR ranks the Gaussian filter first of those four, LPIPS ranks it last.

### Failure case: outside the training data

Same image, noise doubled to σ = 50. Both networks were trained only at σ = 25.

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| Noisy input | 15.20 | 0.147 |
| Gaussian filter, σ = 1.5 px (demo 2) | 24.94 | 0.527 |
| BM3D, told σ = 50 (2007) | **27.79** | **0.729** |
| DnCNN, trained at σ = 25 | 17.49 | 0.192 |
| SwinIR, trained at σ = 25 | 17.06 | 0.180 |

A learned prior is only as wide as its training data. Here the 2007 method beats both networks by about 10 dB, and even a plain Gaussian filter beats them by more than 7 dB.

### Impulse noise: mean vs median

10 % salt-and-pepper noise: noisy 14.72 dB, 3 × 3 mean 22.37 dB, 3 × 3 median **29.54 dB**.

### Low-light enhancement

Synthetic low-light version of the `coffee` image (about 2–6 % of normal light, Poisson + read noise), compared with the true image. *GT-mean PSNR* rescales each output to the true image's mean brightness first.

| Era | Method | PSNR (dB) | SSIM | GT-mean PSNR (dB) |
|---|---|---:|---:|---:|
| – | Dark input, unprocessed | 8.63 | 0.284 | 18.92 |
| – | Dark input × one constant | **18.92** | 0.390 | 18.91 |
| 1 | Global histogram equalization | 16.84 | 0.406 | 17.06 |
| 1 | Gamma 0.4 | 14.46 | 0.389 | 15.24 |
| 1 | CLAHE | 11.43 | 0.461 | 16.25 |
| 1 | Homomorphic filtering | 13.98 | 0.384 | 15.74 |
| 2 | Multi-scale Retinex | 7.39 | 0.314 | 12.76 |
| 2 | LIME | 15.13 | 0.361 | 15.25 |
| 2 | LIME + BM3D (simplified) | 16.15 | 0.609 | 16.21 |
| 3 | Zero-DCE (official weights) | 15.37 | 0.398 | 16.44 |
| 3 | Zero-DCE + DnCNN | 16.73 | **0.682** | **19.44** |

The trivial baseline, the dark input multiplied by one constant, has the **highest PSNR** although it is visibly noisy. Brightness alone moves the dark input from 8.63 to 18.92 dB, so in low light PSNR mostly measures overall brightness and tone, and it disagrees with SSIM and with the eye.

### Realistic is not the same as true

Images downsampled ×4, then upsampled ×4 again:

| Image | Bicubic PSNR (dB) | Real-ESRGAN PSNR (dB) | Bicubic SSIM | Real-ESRGAN SSIM |
|---|---:|---:|---:|---:|
| `coins` | **23.94** | 21.42 | 0.692 | 0.686 |
| `page` (text) | **18.75** | 16.32 | 0.590 | 0.593 |

The GAN output looks sharper but has a lower PSNR, because it invents plausible detail, including letters that do not exist. SSIM barely separates the two.

## Animations

The three animations from the slides, as looping GIFs. The HTML sources are in [`animations/html/`](animations/html/) and run in any browser without dependencies.

| Median vs mean | Fourier series | Convolution |
|:---:|:---:|:---:|
| <img src="animations/median_vs_mean.gif" width="100%" alt="Median vs mean filter on a step edge with outliers"> | <img src="animations/fourier_square_wave.gif" width="100%" alt="Adding sine waves builds a square wave"> | <img src="animations/convolution_kernel.gif" width="100%" alt="A 3x3 kernel sliding over an image"> |
| The median ignores outliers and keeps the edge; the mean is pulled by them. | Adding harmonics turns smooth waves into a sharp square wave. | A 3 × 3 mask slides over the image: the operation a CNN learns. |

## Repository structure

```
dip-evolution/
├── README.md
├── LICENSE                         MIT (code)
├── CITATION.cff                    How to cite this work
├── requirements.txt                Runtime dependencies
├── requirements-dev.txt            + pytest and python-pptx (tests, notes export)
├── pytest.ini
├── demos/                          Two short live-demo scripts used in the talk (self-contained)
│   ├── demo1_classical.py          Era 1: Gaussian vs median, HE and CLAHE (no downloads)
│   └── demo2_restoration.py        Eras 1–3 on the same input, plus the σ = 50 failure case
├── experiments/                    Everything that produced the numbers and figures
│   ├── run_all.py                  Runs every step in order; checks that each step's inputs exist
│   ├── paths.py                    Repository-relative paths
│   ├── common.py                   Test images, noise, metrics, image I/O, figure style
│   ├── plots.py                    The four Matplotlib charts
│   ├── deepmodels.py               DnCNN, Zero-DCE and RRDBNet (Real-ESRGAN) re-implementations; SwinIR loader
│   ├── exp_denoise.py              Denoising across all eras, σ = 50 shift, impulse noise
│   ├── exp_sensitivity.py          Wider parameter grids for the bilateral filter and NL-means
│   ├── exp_enhance.py              Low-light simulation and enhancement across eras
│   ├── exp_misc.py                 Measurement, FFT, Canny, thresholding, segmentation, wavelets,
│   │                               NL-means map, BM3D groups, CNN kernels, diffusion, SAM
│   ├── exp_gan_sr.py               Real-ESRGAN vs bicubic
│   ├── extra_figs.py               y = Ax + n pipeline images
│   ├── equations.py                Every equation on the slides, rendered as PNG
│   └── replot.py                   Re-draws the charts without re-running the experiments
├── scripts/
│   ├── download_models.py          Fetches the official weights, checks SHA-256
│   └── export_speaker_notes.py     Writes presentation/SCRIPT.md from the deck's notes
├── tests/                          pytest suite (the core tests need no weights)
├── results/
│   ├── results*.json               All metrics shown on the slides (reference run)
│   ├── figures/                    Every figure used in the slides
│   └── equations/                  Rendered equations
├── animations/                     3 GIFs + their HTML/JavaScript sources
├── presentation/
│   ├── The_Evolution_of_Digital_Image_Processing.pptx   53 slides with speaker notes
│   ├── The_Evolution_of_Digital_Image_Processing.pdf    The same deck as a PDF
│   ├── SCRIPT.md                   The speaker notes as text
│   └── README.md                   Slide-to-code map and known corrections
└── docs/
    ├── methodology.md              Protocol, parameters, simplifications, limitations
    └── images/                     Images used in this README
```

## Quick start

```bash
git clone https://github.com/<your-username>/dip-evolution.git
cd dip-evolution
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root.

**Demo 1, classical filters** (no downloads, a few seconds):

```bash
python demos/demo1_classical.py            # prints PSNR/SSIM, saves demos/output/demo1_results.png
python demos/demo1_classical.py --show     # also opens the figure
```

**Demo 2, Era 1 vs Era 2 vs Era 3** (needs the small weights, about 5 MB):

```bash
python scripts/download_models.py --light
python demos/demo2_restoration.py              # σ = 25:  DnCNN 30.33 > BM3D 29.92 > Gaussian 27.34 dB
python demos/demo2_restoration.py --sigma 50   # domain shift: BM3D 27.79 dB, DnCNN-25 only 17.49 dB
```

Every random step uses a fixed seed, so the numbers are the same on every run.

<details>
<summary>Expected output figures</summary>

<img src="docs/images/demo1_results.png" alt="Demo 1 output: Gaussian and median filtering, histogram equalization and CLAHE" width="100%">
<img src="docs/images/demo2_sigma25.png" alt="Demo 2 output at sigma 25: Gaussian filter, BM3D and DnCNN" width="100%">
<img src="docs/images/demo2_sigma50.png" alt="Demo 2 output at sigma 50: BM3D adapts, DnCNN trained at sigma 25 fails" width="100%">

</details>

## Reproduce every result

```bash
python scripts/download_models.py        # all official weights, about 570 MB, SHA-256 checked
python experiments/run_all.py            # CPU only: about 4 minutes on an Apple M4 laptop, longer on small machines
python experiments/run_all.py --list     # see the steps
python experiments/run_all.py --steps denoise enhance   # or run only some of them
```

- Outputs overwrite `results/` (JSON) and `results/figures/` (PNG). Use `git diff` / `git status` to see what changed, and `git checkout -- results` to restore the reference results.
- Only the figures used on the slides are committed. A run also writes about 75 other figures and equation images (`git clean -n results` lists them) and the `.npy` arrays that later steps read (ignored by `.gitignore`).
- The test images ship with scikit-image or are fetched by it on first use (`retina` and the thumbnails in `extra_figs.py`), so no dataset download is needed.
- The first LPIPS computation downloads the AlexNet ImageNet weights (about 233 MB) into the PyTorch cache. Together with the model weights, a full reproduction downloads about 800 MB.
- PyTorch is limited to 2 threads so that timings are comparable with the slides. Set `DIP_NUM_THREADS=8` (for example) to run faster.
- The steps `bm3d` and `plots` read arrays written by `denoise` and `enhance`. `run_all.py` refuses to start, and says what to add, if they are missing.
- On a slow or unstable connection a download can break off. `download_models.py` keeps what it received and reports the failed file and its URL; run it again to resume. If LPIPS stops with `invalid hash value`, delete the partial AlexNet file in `~/.cache/torch/hub/checkpoints/` (or `$TORCH_HOME/hub/checkpoints/`) and run the step again.
- Deprecation warnings from torchvision (raised inside `lpips`), from timm and from `torch.meshgrid` (both raised inside SwinIR's model file) are harmless.

### Reproducibility check

On 3 December 2026 the commands above were run on a fresh copy of this repository: Apple M4, macOS, CPU only, PyTorch at this repository's default of 2 threads, with Python 3.13.13, NumPy 2.5.5, SciPy 1.18.1, opencv-python 5.1.0.95, scikit-image 0.26.0, Matplotlib 3.11.2, PyTorch 2.15.0, torchvision 0.29.2, bm3d 4.0.3, lpips 0.1.4, timm 1.0.31, PyMaxflow 1.3.2 and PyWavelets 1.10.0.

- `download_models.py` verified all seven files against their SHA-256, `run_all.py` finished all 18 steps in 220 s, and `pytest` passed all 73 tests, none skipped.
- Every number quoted in this README and on the slides came out the same at the printed precision. The largest difference from the committed `results/` was 0.001 dB (histogram equalization, GT-mean PSNR); all others were below 0.0001. The causes are floating-point differences between machines (OpenCV, PyTorch) and BM3D, whose output varies slightly even between two identical calls.
- 72 of the 89 committed figures were pixel-identical. 13 images differed by at most 2 grey levels, for the same reasons. The remaining 4 are Matplotlib charts whose text was set in DejaVu Sans, because the slides' font, Inter, was not installed.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests check the metrics, the network re-implementations (including the parameter counts quoted on the slides), the classical methods, the scripts and demos, every relative link in the Markdown files, and that every number quoted in this README and on the slides matches `results/`. Tests that need pretrained weights are skipped until `scripts/download_models.py` has been run.

## Pretrained models

No weights are stored in this repository. `scripts/download_models.py` fetches each file from its authors' official release and checks it against the SHA-256 of the exact file used for the results above.

| Model | Used for | Source | Licence |
|---|---|---|---|
| DnCNN (gray σ = 25, colour blind) | Denoising, Era 3 | [KAIR releases](https://github.com/cszn/KAIR/releases/tag/v1.0) | MIT |
| Zero-DCE (`Epoch99.pth`) | Low-light enhancement, Era 3 | [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE) | No licence file upstream; downloaded, not re-hosted |
| SwinIR-M (gray denoising σ = 25) + model file | Denoising, Era 4 | [SwinIR releases](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) | Apache-2.0 |
| Real-ESRGAN x4plus | GAN super-resolution | [Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) | BSD-3-Clause |
| SAM ViT-B | Promptable segmentation, Era 4 | [Segment Anything](https://github.com/facebookresearch/segment-anything) | Apache-2.0 |

DnCNN, Zero-DCE and Real-ESRGAN's RRDBNet are re-implemented in [`experiments/deepmodels.py`](experiments/deepmodels.py) with the same parameter names as the official checkpoints, which are loaded with `strict=True`.

## Presentation and speaker script

- [`presentation/The_Evolution_of_Digital_Image_Processing.pptx`](presentation/The_Evolution_of_Digital_Image_Processing.pptx): the 53 slides, with compact references at the bottom of the slides that need them. A [PDF version](presentation/The_Evolution_of_Digital_Image_Processing.pdf) can be read directly on GitHub.
- [`presentation/SCRIPT.md`](presentation/SCRIPT.md): the speaker notes as text, slide by slide (about 10,000 words; a full script to choose from rather than a timed talk).
- [`presentation/README.md`](presentation/README.md): which script produced each slide, and a list of known corrections to the slides.

## Limitations

- **One image, one noise sample per experiment.** The tables illustrate how the eras differ; they are not a benchmark. Published benchmark numbers (for example BSD68 for DnCNN) are quoted on the slides.
- **Classical parameters were tuned for the best PSNR on the test image itself**, which favours the classical methods. The bilateral filter's grid was too narrow (see the footnote above).
- **Metrics disagree.** PSNR and LPIPS rank the simple denoisers in opposite orders, and in low light PSNR mostly tracks brightness.
- **The low-light image is synthetic**, so a true reference exists; real low-light photos have no such reference.
- **Simplified re-implementations.** LIME uses the paper's fast solver with its simplest weighting, and LIME + BM3D skips the paper's illumination-weighted blending.
- **CPU timings** come from one run on a shared 2-core cloud CPU and show orders of magnitude only.

Details: [`docs/methodology.md`](docs/methodology.md).

## References

Main sources behind the methods and claims in the talk (every slide carries its own citations):

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
2. J. Canny, "A computational approach to edge detection," *IEEE TPAMI*, 8(6), 1986.
3. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. SMC*, 9(1), 1979.
4. J. Sauvola and M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognition*, 33(2), 2000.
5. K. Zuiderveld, "Contrast limited adaptive histogram equalization," *Graphics Gems IV*, 1994.
6. P. Perona and J. Malik, "Scale-space and edge detection using anisotropic diffusion," *IEEE TPAMI*, 12(7), 1990.
7. L. Rudin, S. Osher and E. Fatemi, "Nonlinear total variation based noise removal algorithms," *Physica D*, 60, 1992.
8. A. Chambolle, "An algorithm for total variation minimization and applications," *J. Math. Imaging and Vision*, 20, 2004.
9. C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," *ICCV*, 1998.
10. D. Donoho, "De-noising by soft-thresholding," *IEEE Trans. Information Theory*, 41(3), 1995.
11. S. G. Chang, B. Yu and M. Vetterli, "Adaptive wavelet thresholding for image denoising and compression," *IEEE TIP*, 9(9), 2000.
12. A. Buades, B. Coll and J.-M. Morel, "A non-local algorithm for image denoising," *CVPR*, 2005.
13. K. Dabov, A. Foi, V. Katkovnik and K. Egiazarian, "Image denoising by sparse 3-D transform-domain collaborative filtering," *IEEE TIP*, 16(8), 2007.
14. E. Land and J. McCann, "Lightness and Retinex theory," *JOSA*, 61(1), 1971.
15. D. J. Jobson, Z. Rahman and G. A. Woodell, "A multiscale retinex for bridging the gap between color images and the human observation of scenes," *IEEE TIP*, 6(7), 1997.
16. X. Guo, Y. Li and H. Ling, "LIME: Low-light image enhancement via illumination map estimation," *IEEE TIP*, 26(2), 2017.
17. Y. Boykov and M.-P. Jolly, "Interactive graph cuts for optimal boundary & region segmentation," *ICCV*, 2001.
18. V. Caselles, R. Kimmel and G. Sapiro, "Geodesic active contours," *IJCV*, 22(1), 1997.
19. A. Krizhevsky, I. Sutskever and G. Hinton, "ImageNet classification with deep convolutional neural networks," *NeurIPS*, 2012.
20. K. Zhang, W. Zuo, Y. Chen, D. Meng and L. Zhang, "Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising," *IEEE TIP*, 26(7), 2017.
21. O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," *MICCAI*, 2015.
22. C. Guo et al., "Zero-reference deep curve estimation for low-light image enhancement," *CVPR*, 2020.
23. X. Wang, L. Xie, C. Dong and Y. Shan, "Real-ESRGAN: Training real-world blind super-resolution with pure synthetic data," *ICCV Workshops*, 2021.
24. J. Liang et al., "SwinIR: Image restoration using Swin Transformer," *ICCV Workshops*, 2021.
25. J. Ho, A. Jain and P. Abbeel, "Denoising diffusion probabilistic models," *NeurIPS*, 2020.
26. A. Kirillov et al., "Segment Anything," *ICCV*, 2023.
27. Z. Wang, A. Bovik, H. Sheikh and E. Simoncelli, "Image quality assessment: From error visibility to structural similarity," *IEEE TIP*, 13(4), 2004.
28. R. Zhang, P. Isola, A. Efros, E. Shechtman and O. Wang, "The unreasonable effectiveness of deep features as a perceptual metric," *CVPR*, 2018.
29. Y. Blau and T. Michaeli, "The perception-distortion tradeoff," *CVPR*, 2018.

## Citation

If this material helps your teaching or research, please cite it (GitHub also reads [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{imam2026dipevolution,
  author       = {Ahasan Md Imam},
  title        = {The Evolution of Digital Image Processing: From Classical Mathematical Algorithms to AI-Driven Visual Intelligence},
  year         = {2026},
  howpublished = {\url{https://github.com/<your-username>/dip-evolution}},
  note         = {Research presentation, Chongqing University}
}
```

## License

The source code is released under the [MIT License](LICENSE). The MIT License covers the code; the presentation, figures and animations are the author's academic work and are not separately licensed. Pretrained weights are **not** included; they are downloaded from their authors' releases and remain under their own licences (see [Pretrained models](#pretrained-models)). The test images are sample images distributed with [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html); `camera`, `coffee`, `chelsea` and `retina` are CC0, and `coins` comes from the Brooklyn Museum collection (see [`docs/methodology.md`](docs/methodology.md#1-test-data)).

## Acknowledgements

Thanks to the authors of KAIR, SwinIR, Zero-DCE, Real-ESRGAN, Segment Anything, BM3D, LPIPS and scikit-image for releasing their code and weights.
