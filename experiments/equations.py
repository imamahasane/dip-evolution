import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import EQUATIONS

plt.rcParams.update({"mathtext.fontset": "cm", "savefig.transparent": True})
INK_ON_LIGHT = "#1A2030"   
INK_ON_DARK = "#E9ECF2"    

EQ = {
    "forward": r"$y \;=\; A\,x \;+\; n$",
    "map": r"$\hat{x} \;=\; \arg\min_{x}\; \frac{1}{2}\,\Vert y - A x\Vert_2^{2} \;+\; \lambda\, R(x)$",
    "gauss_pdf": r"$p(n) = \frac{1}{\sqrt{2\pi}\,\sigma}\, e^{-n^{2}/2\sigma^{2}}$",
    "gauss_kernel": r"$G_\sigma(u,v) = \frac{1}{2\pi\sigma^{2}}\, e^{-(u^{2}+v^{2})/2\sigma^{2}}$",
    "avg_var": r"$\mathrm{Var}\,[\,\bar{y}\,] = \sigma^{2}/K$",
    "he": r"$s = T(r) = (L-1)\int_{0}^{r} p_r(w)\,dw$",
    "gamma_slope": r"$\frac{d}{dr}\, r^{\gamma} = \gamma\, r^{\gamma-1} \;\rightarrow\; \infty \quad (r \rightarrow 0,\ \gamma<1)$",
    "conv": r"$f * h \;\;\Longleftrightarrow\;\; F \cdot H$",
    "homo": r"$\ln f = \ln i + \ln r$",
    "homo_H": r"$H(u,v) = (\gamma_H-\gamma_L)\,[\,1-e^{-c\,D^{2}/D_0^{2}}\,] + \gamma_L$",
    "otsu": r"$\sigma_B^{2}(t) = q_1(t)\, q_2(t)\, [\mu_1(t)-\mu_2(t)]^{2}$",
    "r_tikhonov": r"$R(x) = \Vert \nabla x \Vert_2^{2}$",
    "r_tv": r"$R(x) = \Vert \nabla x \Vert_1$",
    "r_sparse": r"$R(x) = \Vert \Psi x \Vert_1$",
    "r_nonlocal": r"$R(x) = \sum_{i}\, \Vert P_i x - \mathrm{group}(P_i x) \Vert^{2}$",
    "pm": r"$\partial_t I = \mathrm{div}\,(\, g(\Vert\nabla I\Vert)\, \nabla I \,)$",
    "soft": r"$\eta_\tau(w) = \mathrm{sign}(w)\,\max(|w|-\tau,\,0)$",
    "nlm": r"$\hat{x}(i) = \sum_{j} w(i,j)\, y(j), \qquad w(i,j) \propto e^{-\Vert P_i - P_j\Vert^{2}/h^{2}}$",
    "retinex": r"$R = \log I - \log(G_\sigma * I)$",
    "lime": r"$\min_{T}\; \Vert \hat{T}-T\Vert_F^{2} + \alpha\, \Vert W \circ \nabla T \Vert_1$",
    "dncnn": r"$\ell(\Theta) = \frac{1}{2N}\sum_{i} \Vert \mathcal{R}(y_i;\Theta) - (y_i - x_i)\Vert_F^{2}$",
    "le": r"$LE(I;\alpha) = I + \alpha\, I\,(1-I)$",
    "le_deriv": r"$\frac{d\,LE}{dI} = 1+\alpha(1-2I) \;\geq\; 1-|\alpha| \;\geq\; 0$",
    "attn": r"$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(QK^{\top}/\sqrt{d}\right) V$",
    "ddpm_fwd": r"$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_t}\, x_{t-1},\ \beta_t I\right)$",
    "ddpm_closed": r"$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\;\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$",
    "ddpm_loss": r"$\mathcal{L} = \mathbb{E}_{x_0,\epsilon,t}\, \Vert \epsilon - \epsilon_\theta(x_t, t) \Vert^{2}$",
    "tweedie": r"$\nabla_{x_t} \log p(x_t) \;\approx\; -\,\epsilon_\theta(x_t,t)\,/\sqrt{1-\bar{\alpha}_t}$",
    "dps": r"$\nabla \log p(x_t \mid y) \;=\; \nabla \log p(x_t) \;+\; \nabla \log p(y \mid x_t)$",
    "psnr": r"$\mathrm{PSNR} = 10\,\log_{10}\, \frac{1}{\mathrm{MSE}}$",
    "complexity": r"$\mathcal{O}((HW)^{2}C) \;\longrightarrow\; \mathcal{O}(HW\,C^{2})$",
    "he_proof": r"$p_s(s) = p_r(r)\,\left|\frac{dr}{ds}\right| = p_r(r)\,\frac{1}{(L-1)\,p_r(r)} = \frac{1}{L-1}$",
    "otsu_kmeans": r"$\sigma_T^{2} = \sigma_W^{2}(t) + \sigma_B^{2}(t) \;\Rightarrow\; \arg\max_t \sigma_B^{2} = \arg\min_t \sigma_W^{2}$",
    "sinc": r"$H(u,v) = \mathbf{1}[D \leq D_0] \;\Longleftrightarrow\; h(x,y) \propto \frac{J_1(2\pi D_0 \rho)}{\rho}$",
    "bayes": r"$\hat{x}_{\mathrm{MAP}} = \arg\max_x\, p(y\mid x)\,p(x) = \arg\min_x\, -\log p(y\mid x) - \log p(x)$",
}


def render(tex, path, color):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=34, color=color)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dark", action="store_true", help="also render light-ink versions for dark backgrounds")
    a = ap.parse_args()
    tones = [("p", INK_ON_LIGHT)] + ([("d", INK_ON_DARK)] if a.dark else [])
    for name, tex in EQ.items():
        for suffix, color in tones:
            render(tex, EQUATIONS / f"eq_{name}_{suffix}.png", color)
    print(f"{len(EQ) * len(tones)} equations rendered into {EQUATIONS}")


if __name__ == "__main__":
    main()
