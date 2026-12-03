import numpy as np

import plots
from common import OUT, add_gauss, camera
from paths import RESULTS


def main():
    x = camera()
    plots.noise_histogram(x, add_gauss(x, 25))
    plots.wavelet_histogram(x)
    if not (RESULTS / "enh_low.npy").exists():
        raise SystemExit("replot.py needs the enhancement outputs first. Run:  python experiments/run_all.py --steps enhance plots")
    low, he, clahe = (np.load(f"{OUT}/enh_{n}.npy") for n in ("low", "he", "clahe"))
    plots.enhancement_histograms(low, he, clahe)
    plots.zerodce_curves()
    print("ok")


if __name__ == "__main__":
    main()
