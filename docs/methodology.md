# Methodology

This document describes exactly how every experimental number and figure in the presentation was produced: the test data, the degradations, the methods and their settings, the metrics, and the simplifications that a reader should know about. Code references are to files in [`experiments/`](../experiments/). The README gives the results; this page explains them.

The experiments are **illustrations of how the four eras behave, not a benchmark**. Each comparison uses one image and one noise realisation. Where the slides quote published benchmark numbers (BSD68, LOL-v1, ImageNet), those numbers come from the cited papers and were not reproduced here.

## 1. Test data

All inputs are sample images that ship with (or are fetched by) scikit-image, so no dataset download is needed.

| Image | Size | Used for | Licence (from scikit-image's documentation) |
|---|---|---|---|
| `camera` | 512 × 512 grey | denoising, Era 1 figures, FFT, Canny, diffusion | CC0 (photographer: Lav Varshney) |
| `coffee` | 400 × 600 RGB | low-light enhancement, FFT swap, SAM | CC0 (photographer: Rachel Michetti) |
| `coins` | 303 × 384 grey | segmentation, GAN super-resolution, SAM | Brooklyn Museum collection |
| `page` | 191 × 384 grey | thresholding, GAN super-resolution, σ = 60 test | scikit-image sample data |
| `chelsea` | 300 × 451 RGB | SAM | CC0 (photographer: Stefan van der Walt) |
| `retina` | 1411 × 1411 RGB, used at 1/3 | SAM | CC0 (Mikael Häggström) |

Images are converted to float64 in [0, 1] with `skimage.img_as_float`.

## 2. Metrics

All metrics compare an estimate with the clean reference, after clipping the estimate to [0, 1] (`common.py`).

* **PSNR** = 10 log₁₀(1 / MSE) dB, with data range 1 (`skimage.metrics.peak_signal_noise_ratio`).
* **SSIM** uses scikit-image's defaults: a 7 × 7 **uniform** window, and colour images are scored per channel and averaged. The reference implementation of Wang et al. (2004) uses an 11 × 11 Gaussian window (σ = 1.5), so these SSIM values are internally consistent but can differ by a few thousandths from numbers computed with that version.
* **LPIPS** (Zhang et al., 2018), AlexNet variant, `lpips` package 0.1.x. Grey images are repeated to three channels and scaled to [−1, 1]. The first run downloads the AlexNet ImageNet weights (about 233 MB) into the PyTorch cache. LPIPS is reported only for the main denoising table.
* **GT-mean PSNR** (low-light only): the output is multiplied by one constant so that its mean equals the reference's mean, and PSNR is computed again. It separates "wrong overall brightness" from other errors.
* **CPU seconds**: wall-clock time of the method call only (not the parameter search), `time.perf_counter`, PyTorch limited to 2 threads (`DIP_NUM_THREADS`), measured once on a shared 2-core cloud CPU. They show orders of magnitude, not precise speeds.

## 3. Denoising (`exp_denoise.py`)

**Degradation.** y = x + n with n ~ N(0, (25/255)²), seed 0, not clipped (the pretrained networks were trained on unclipped noise).

**Parameter choice.** Methods with a free parameter are run on a small grid and the value with the **best PSNR on this same image** is kept. This oracle choice is optimistic for the classical methods; the networks get no such help.

| Era | Method | Implementation | Setting (grid searched) |
|---|---|---|---|
| 1 | Gaussian filter | `cv2.GaussianBlur` | σ = 1.0 px (0.6, 0.8, 1.0, 1.2, 1.5, 2.0) |
| 1 | Median filter | `cv2.medianBlur` on the input quantised to uint8 | 5 × 5 (3, 5, 7) |
| 2 | Bilateral | `cv2.bilateralFilter`, d = 9, σ_s = 3 | σ_r = 0.15 (0.06–0.15) ⚠ |
| 2 | Total variation | `denoise_tv_chambolle` (Chambolle, 2004) | weight = 0.08 (0.06–0.15) |
| 2 | Wavelet | `denoise_wavelet`, BayesShrink, soft threshold, true σ | – |
| 2 | Non-local means | `denoise_nl_means`, 7 × 7 patches, 21 × 21 search, fast mode, true σ | h = 0.6σ (0.6, 0.8, 1.0) ⚠ |
| 2 | BM3D | `bm3d` package (reference implementation), true σ | – |
| 3 | DnCNN | `deepmodels.DnCNN`, official KAIR weights `dncnn_25.pth` | – |
| 4 | SwinIR-M | official model file and weights (grey, σ = 25), 256 × 256 tiles with 32-px overlap, overlaps averaged | – |

⚠ The chosen value lies **at the edge of its grid**, so the true optimum could lie outside it. `exp_sensitivity.py` checks this on wider grids (`results/results_sensitivity.json`):

| Parameter | Value in the reference run | Best on the wider grid | Effect |
|---|---|---|---|
| bilateral σ_r | 0.15 → 26.88 dB, SSIM 0.572 | **0.25 → 28.12 dB, SSIM 0.700** | **+1.24 dB: the bilateral filter is under-tuned** |
| NL-means h | 0.6σ → 29.13 dB | 0.6σ (0.5σ gives 29.127 dB) | none: the reference value is already the optimum |

So the bilateral number in the tables understates the method. Tuned properly, the bilateral filter beats the Gaussian filter (28.12 vs 27.34 dB) and every other Era 1 filter, but it stays below total variation (28.86 dB). The conclusions about TV, NL-means, BM3D and the networks are unchanged. The reference numbers are kept as they are because they are the ones shown on the slides; see [`presentation/README.md`](../presentation/README.md) for the slides this affects.

**Domain shift (σ = 50).** Same image, noise σ = 50/255, seed 1. BM3D is told σ = 50; DnCNN and SwinIR keep their σ = 25 weights. Only PSNR and SSIM are recorded.

**Impulse noise.** 10 % of pixels set to 0 or 1 (5 % each, seed 2); 3 × 3 mean (`cv2.blur`) vs 3 × 3 median.

## 4. Low-light enhancement (`exp_enhance.py`)

**Simulation.** Because the dark image is synthesised from `coffee`, the true image is known:

1. linearise: L = gt^2.2;
2. darken with a smooth illumination field i(u, v) = 0.06 · (0.25 + 0.75 · exp(−‖(u, v) − (0.8W, 0.25H)‖² / (2 (0.42W)²))), which ranges from about 1.9 % to 6 % of normal exposure (brightest at the upper right);
3. photon shot noise: Poisson(L · i · 3000) / 3000 (full well 3000), then Gaussian read noise with σ = 0.0015 (seed 3);
4. clip to [0, 1] and re-apply the display gamma: low = raw^(1/2.2).

`demos/demo1_classical.py` contains a copy of this simulation; a test checks that both produce identical images.

| Era | Method | Setting |
|---|---|---|
| – | Input × one constant | the dark input scaled so its mean equals the reference's mean (a deliberately trivial baseline) |
| 1 | Global HE | `cv2.equalizeHist` on V (HSV) |
| 1 | Gamma | s = r^0.4 |
| 1 | CLAHE | `cv2.createCLAHE` on L (CIELAB), clip 3, 8 × 8 tiles |
| 1 | Homomorphic | V channel: ln → FFT → H(u,v) = (γ_H − γ_L)(1 − e^{−cD²/D₀²}) + γ_L, γ_L = 0.5, γ_H = 1.6, c = 1, D₀ = 20 → IFFT → exp; percentile stretch |
| 2 | Multi-scale Retinex | Jobson et al. (1997), scales 15/80/250, per-channel 1st–99th percentile stretch |
| 2 | LIME | own re-implementation, α = 0.15, γ = 0.8 (see below) |
| 2 | LIME + BM3D | BM3D (`bm3d_rgb`, σ = 0.08) on the LIME output (see below) |
| 3 | Zero-DCE | official weights `Epoch99.pth`, 8 curve iterations |
| 3 | Zero-DCE + DnCNN | DnCNN colour blind model (KAIR) applied after Zero-DCE |

**Simplifications to know about**

* **LIME** follows the paper's fast solver: the L1 structure prior is approximated by a weighted quadratic term with weights 1 / (|∇T̂| + ε), using the paper's weighting strategy I (W = 1), which reduces the refinement to one sparse linear system. The paper's other weighting strategies (Gaussian-smoothed weights) are not implemented.
* **LIME + BM3D is simplified.** The LIME paper denoises only the luminance channel and blends the denoised and original results using the illumination map (R ∘ T + R_d ∘ (1 − T)). Here BM3D runs on all three RGB channels with one global σ = 0.08. Because LIME amplifies the noise by 1/T^0.8, the noise is much stronger in dark regions than σ = 0.08 assumes. As a result coloured noise remains in the darkest regions, while bright regions are smoothed. This is a fair picture of "Retinex, then a separate denoiser", but not of the paper's exact pipeline.
* **Zero-DCE's sign convention.** The paper writes one curve step as LE(I) = I + α I (1 − I); the official code, which the weights were trained with, computes x + a (x² − x), i.e. a = −α. The re-implementation follows the code, so the official weights load and behave exactly as intended.

**Reading the low-light results.** Matching the mean brightness alone raises the dark input from 8.63 dB to 18.92 dB, so global brightness can move PSNR by about 10 dB. The trivial "× one constant" baseline has the highest plain PSNR of all methods. After GT-mean alignment, Zero-DCE + DnCNN is best (19.44 dB). LIME + BM3D gains only 0.05 dB from GT-mean alignment (16.15 → 16.21 dB). Its lower PSNR is therefore not a matter of overall brightness: it comes from LIME's local tone changes and the residual noise in dark regions described above.

## 5. GAN super-resolution (`exp_gan_sr.py`)

Crops of `page` (184 × 376) and `coins` (300 × 384) are downsampled ×4 with area averaging, then upsampled ×4 by bicubic interpolation (`cv2.INTER_CUBIC`) and by Real-ESRGAN x4plus (official weights, EMA parameters). The grey input is repeated to three channels for the network, and its output is averaged back to grey. Real-ESRGAN was trained on synthetic real-world degradations (blur, noise, JPEG), not on clean area downsampling. The experiment therefore shows what a GAN does with a clean but tiny input; it is not a benchmark of the model. The figures on slide 48 are the top 64 rows of the `page` results.

## 6. Illustrative figures (`exp_misc.py`, `extra_figs.py`)

These parts produce figures rather than benchmark numbers.

| Part | What is computed | Notes |
|---|---|---|
| `measure` | 64 × 64 sampling, 3-bit quantisation, Poisson noise at 200 and 20 photons peak, noise histogram | |
| `fft` | ideal vs Gaussian low-pass at D₀ = 30 frequency samples; magnitude/phase swap of `camera` and grey `coffee` | |
| `canny` | Gaussian σ = 1.6 → Sobel → non-maximum suppression (4 directions) → thresholds (high = 85th percentile of thinned edges, low = 0.4 × high) → hysteresis | own implementation of the stages; `np.roll` wraps at the image border |
| `thresh` | Otsu vs Sauvola (25 × 25, k = 0.2) on `page`; Otsu, graph cut, Chan–Vese and a morphological geodesic active contour on `coins` + Gaussian noise (σ = 0.12, seed 7) | graph cut: squared distance to the two Otsu class means as the data term, Potts smoothness λ = 0.6 × 0.25 on the 4-neighbour grid, solved exactly with PyMaxflow; the contour is scikit-image's morphological GAC (Caselles et al., 1997; Márquez-Neila et al., 2014), balloon −1, 230 iterations |
| `wavelet` | two-level Haar decomposition; histogram of the finest diagonal coefficients on a log scale against a Gaussian of equal variance | |
| `nlm` | NL-means weights of every pixel in a **121 × 121** window around pixel (300, 268), 7 × 7 patches, h = 0.6σ, scikit-image's weight formula | the denoising run itself uses a 21 × 21 search window; the larger window is only for the illustration |
| `bm3d` | the 16 blocks (8 × 8) closest to a reference block in a 39 × 39 search, plain Euclidean distance on the noisy image; the same blocks cut from the real BM3D output | the matching is illustrative; BM3D's own matching differs in detail |
| `cnn` | DnCNN's 64 first-layer kernels, read from the official weights; hand-designed Sobel, Laplacian and Gaussian masks | |
| `diffusion` | DDPM forward process x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε, linear β from 10⁻⁴ to 0.02, T = 1000, seed 11 | array index t is step t + 1 in the paper's 1-based notation, so the last frame is step 1000 |
| `sam` | SAM ViT-B (official weights), one positive click per image, the highest-scoring of three masks | the reported "score" is SAM's own predicted IoU, not a measured accuracy |
| `extra_figs.py` | y = Ax + n pipeline images (Gaussian blur σ = 2.5, noise σ = 20, seed 9) and application thumbnails | |

## 7. Extra result not shown on the slides

`exp_misc.py halluc` repeats the domain-shift test on text: `page` with σ = 60 noise (seed 4).

| Method | PSNR (dB) |
|---|---:|
| Noisy input | 13.83 |
| DnCNN, trained at σ = 25 | 15.45 |
| SwinIR, trained at σ = 25 (input cropped to 184 × 384) | 14.87 |
| BM3D, told σ = 60 | 22.09 |

The networks again improve the input by less than 2 dB, while BM3D gains more than 8 dB. This agrees with the σ = 50 result.

## 8. Limitations and threats to validity

1. **One image per task, one noise realisation.** Differences of a few tenths of a dB (for example DnCNN vs BM3D, +0.41 dB) are within what another image or noise seed could change. The ordering of the eras agrees with published benchmarks, which the slides quote separately.
2. **Oracle parameters for the classical methods**, tuned on the test image itself. The grid for the bilateral filter was too narrow: tuned on a wider grid it gains 1.24 dB (Section 3).
3. **The metrics disagree with each other.** Among the simple denoisers, PSNR ranks Gaussian > wavelet > bilateral > median, while LPIPS ranks them in exactly the reverse order. The three metrics agree only from total variation upwards. In low light, global brightness dominates PSNR (Section 4).
4. **Synthetic low light.** Real low-light photos have no reference image and have more complex noise (fixed-pattern noise, demosaicking, compression).
5. **Re-implementations.** LIME and the LIME + BM3D pipeline are simplified (Section 4). DnCNN, Zero-DCE and RRDBNet are re-written, but load the official checkpoints with `strict=True`.
6. **Timings** come from one run on a shared 2-core CPU, with PyTorch limited to 2 threads. They show orders of magnitude only.
7. **Software versions and BM3D.** Results can change slightly with library versions and CPU architecture (see the README's reproducibility section). The `bm3d` package is also not bit-for-bit deterministic: calling it twice on the same input gave pixel values that differ by up to 6 × 10⁻⁴. This moves BM3D's PSNR in about the sixth significant digit, far below the printed precision, but it means BM3D outputs cannot be compared bit for bit between runs.

## 9. Random seeds

| Seed | Used for |
|---|---|
| 0 | Gaussian noise σ = 25 on `camera` (denoising, all Era 1 figures, demo 1, demo 2 at σ = 25) |
| 1 | Gaussian noise σ = 50 on `camera` (domain shift, demo 2 at σ = 50) |
| 2 | salt-and-pepper mask |
| 3 | low-light simulation (Poisson, then read noise) |
| 4 | Gaussian noise σ = 60 on `page` |
| 5 | Poisson measurement figures |
| 7 | noisy `coins` for segmentation |
| 9 | y = Ax + n pipeline figure |
| 11 | diffusion noise ε |
