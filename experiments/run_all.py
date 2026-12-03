
import argparse
import subprocess
import sys
import time
from pathlib import Path

from paths import RESULTS

HERE = Path(__file__).resolve().parent

# step: (script and arguments, what it produces, approximate time on a 2-core CPU)
STEPS = {
    "denoise":   (["exp_denoise.py"], "all-era denoising table, sigma 50 shift, impulse noise", "6 min (SwinIR dominates)"),
    "sensitivity": (["exp_sensitivity.py"], "wider parameter grids for bilateral and NL-means (docs only)", "10 s"),
    "enhance":   (["exp_enhance.py"],"low-light enhancement: HE, gamma, CLAHE, homomorphic, MSR, LIME, Zero-DCE", "2 min"),
    "measure":   (["exp_misc.py", "measure"], "sampling, quantization, shot-noise figures", "<10 s"),
    "fft":       (["exp_misc.py", "fft"], "ideal vs Gaussian low-pass, phase/magnitude swap", "<10 s"),
    "canny":     (["exp_misc.py", "canny"], "Canny stages", "<10 s"),
    "thresh":    (["exp_misc.py", "thresh"], "Otsu vs Sauvola, graph cut, active contours", "30 s"),
    "wavelet":   (["exp_misc.py", "wavelet"], "Haar decomposition and coefficient histogram", "<10 s"),
    "nlm":       (["exp_misc.py", "nlm"], "non-local means weight map", "<10 s"),
    "bm3d":      (["exp_misc.py", "bm3d"], "block matching and 3-D groups", "20 s"),
    "cnn":       (["exp_misc.py", "cnn"], "DnCNN first-layer kernels", "<10 s"),
    "diffusion": (["exp_misc.py", "diffusion"], "DDPM forward process", "<10 s"),
    "halluc":    (["exp_misc.py", "halluc"], "extra domain-shift test: sigma 60 on text (not on the slides)", "1 min"),
    "sam":       (["exp_misc.py", "sam"], "Segment Anything, one click per object", "1 min"),
    "gan":       (["exp_gan_sr.py"], "Real-ESRGAN vs bicubic on coins and text", "1 min"),
    "extra":     (["extra_figs.py"], "y = Ax + n pipeline images", "<10 s"),
    "equations": (["equations.py"], "every equation as a PNG", "<10 s"),
    "plots":     (["replot.py"], "the four matplotlib charts", "<10 s"),
}

NEEDS = {"bm3d": ("denoise", "den_bm3d.npy"), "plots": ("enhance", "enh_low.npy")}


def missing_prerequisites(selected, results_dir=RESULTS):
    """Messages for selected steps whose input array neither exists nor is produced earlier in this run."""
    problems = []
    for step in selected:
        if step in NEEDS:
            pre, filename = NEEDS[step]
            if pre not in selected and not (results_dir / filename).exists():
                problems.append(f"step '{step}' needs results/{filename}, written by step '{pre}'. "
                                f"Add it:  --steps {pre} {step}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", choices=list(STEPS), help="run only these steps (default: all)")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    a = ap.parse_args()
    if a.list:
        for k, (_, what, t) in STEPS.items():
            print(f"{k:12s} {t:>24s}  {what}")
        return
    selected = [s for s in STEPS if s in a.steps] if a.steps else list(STEPS)
    problems = missing_prerequisites(selected)
    if problems:
        sys.exit("\n".join(problems))
    failed = []
    for name in selected:
        cmd, what, _ = STEPS[name]
        print(f"\n=== {name}: {what}", flush=True)
        t = time.perf_counter()
        r = subprocess.run([sys.executable, *cmd], cwd=HERE)
        print(f"=== {name}: {'ok' if r.returncode == 0 else 'FAILED'} in {time.perf_counter() - t:.0f} s", flush=True)
        if r.returncode:
            failed.append(name)
    if failed:
        sys.exit(f"\nFailed steps: {', '.join(failed)}")
    print("\nAll steps finished. See results/ and results/figures/.")


if __name__ == "__main__":
    main()
