"""Regenerate the paper figures.

Figures
-------
fig_reliability : reliability curves (nominal vs empirical coverage), MPIIGaze Fold 0, B=200
fig_budget      : marginal CPE / worst-group CPE / interval width vs calibration budget
fig_schematic   : marginal (global warp) vs conditional (ours) recalibration

Inputs
------
RUNS_TPL : per-sample prediction CSV per fold with columns
           Pred_{1,2}, Var_{1,2}, True_{1,2}, Head_{1,2}, Sharp_L/R, Subject
REPORTS  : directory holding lowparam_summary.csv (default: ../results)

Usage
-----
    python scripts/make_paper_figs.py
    RUNS_TPL="runs/MPII_R18_aleatoric_Fold_{f}/Test_result.csv" python scripts/make_paper_figs.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
from lowparam import BasePlusConditional  # noqa: E402

RUNS = os.environ.get("RUNS_TPL", os.path.join(ROOT, "runs", "MPII_R18_aleatoric_Fold_{f}", "Test_result.csv"))
REPORTS = os.environ.get("REPORTS", os.path.join(ROOT, "results"))
OUT = os.environ.get("FIG_OUT", os.path.join(ROOT, "figs"))
EPS = 1e-6

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C_GREY, C_BLUE, C_ORANGE, C_GREEN = "#555555", "#2b6cb0", "#c05621", "#276749"
GRID = np.round(np.linspace(0.05, 0.95, 19), 4)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)


def isotonic_map(u):
    u = np.sort(np.clip(np.asarray(u, float), EPS, 1 - EPS))
    x = (np.arange(len(u)) + 1) / (len(u) + 1)
    return IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(x, u)


class Uncal:
    """The network as it is: q_p = mu + sigma * Phi^-1(p)."""

    def quantiles(self, df, probs, k):
        sd = np.sqrt(np.maximum(df[f"Var_{k}"].to_numpy(float), EPS))
        z = norm.ppf(np.clip(np.asarray(probs, float), EPS, 1 - EPS))
        return df[f"Pred_{k}"].to_numpy(float)[None, :] + sd[None, :] * z[:, None]


class GlobalMap:
    """Baseline: one monotone PIT map per subject, q_p = mu + sigma Phi^-1(R(p)).

    This is ~10 lines and it is the whole of the audited recalibration rule: because R
    does not depend on x, the calibrated sigma is a positive multiple of the original one.
    """

    def fit(self, cal):
        self.R = {}
        for k in (1, 2):
            sd = np.sqrt(np.maximum(cal[f"Var_{k}"].to_numpy(float), EPS))
            u = norm.cdf((cal[f"True_{k}"].to_numpy(float) - cal[f"Pred_{k}"].to_numpy(float)) / sd)
            self.R[k] = isotonic_map(u)
        return self

    def quantiles(self, df, probs, k):
        sd = np.sqrt(np.maximum(df[f"Var_{k}"].to_numpy(float), EPS))
        z = norm.ppf(np.clip(self.R[k].transform(np.asarray(probs, float)), EPS, 1 - EPS))
        return df[f"Pred_{k}"].to_numpy(float)[None, :] + sd[None, :] * z[:, None]


def cpe_of(y, q):
    cov = (y[None, :] <= q).mean(axis=1)
    return float(np.sqrt(np.mean((cov - GRID) ** 2)))


def build_reliability():
    """Mirror the stability harness: half pool / half fixed eval, per-subject fitting."""
    fold, B, seed = 0, 200, 0
    df = pd.read_csv(RUNS.format(f=fold))

    rng = np.random.default_rng(seed)
    curves = {"uncal": {1: [], 2: []}, "paper": {1: [], 2: []}, "ours": {1: [], 2: []}}
    cpes = {m: {1: [], 2: []} for m in curves}

    for _, sub in df.groupby("Subject"):
        sub = sub.reset_index(drop=True)
        order = rng.permutation(len(sub))
        half = len(sub) // 2
        pool = sub.iloc[order[:half]].reset_index(drop=True)
        ev = sub.iloc[order[half:]].reset_index(drop=True)
        cal = pool.iloc[rng.choice(len(pool), size=B, replace=False)].reset_index(drop=True)

        models = {"uncal": Uncal(),
                  "paper": GlobalMap().fit(cal),
                  "ours": BasePlusConditional(feature="logsigma", mode="scale_shift", lam=0.5).fit(cal)}
        for m, mdl in models.items():
            for k in (1, 2):
                y = ev[f"True_{k}"].to_numpy(float)
                q = mdl.quantiles(ev, GRID, k)
                curves[m][k].append((y[None, :] <= q).mean(axis=1))
                cpes[m][k].append(cpe_of(y, q))

    out = {}
    for m in curves:
        out[m] = {k: (GRID, np.mean(curves[m][k], axis=0), float(np.mean(cpes[m][k]))) for k in (1, 2)}
        print(f"  {m:6s} CPE(pitch)={out[m][1][2]:.4f}  CPE(yaw)={out[m][2][2]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
    sty = {"uncal": ("Uncalibrated", C_GREY, "-", "o"),
           "paper": ("Global warp (baseline)", C_BLUE, "-", "s"),
           "ours": ("Conditional, ours", C_ORANGE, "--", "^")}
    for ax, k in zip(axes, (1, 2)):
        ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":", label="Ideal")
        for m in ("uncal", "paper", "ours"):
            lab, c, ls, mk = sty[m]
            lv, cov, _ = out[m][k]
            ax.plot(lv, cov, ls, color=c, marker=mk, ms=2.2, lw=1.0, label=lab)
        ax.set_xlabel("Nominal coverage $p$")
        ax.set_title("pitch" if k == 1 else "yaw")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel("Empirical coverage")
    axes[0].legend(loc="lower right", frameon=False)
    save(fig, "fig_reliability")
    plt.close(fig)


def build_budget():
    low = pd.read_csv(os.path.join(REPORTS, "lowparam_summary.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.15))
    sty = {"paper_global": ("Global warp (baseline)", C_BLUE, "o", 0.16),
           "ours_scaleshift4": ("Ours, 4+4 params", C_ORANGE, "s", 0.28),
           "ours_scale2": ("Ours, 2+2 params", C_GREEN, "^", 0.40)}
    panels = [("cpe_mean", "cpe_std", "Marginal CPE $\\downarrow$", "CPE"),
              ("worstbin_mean", "worstbin_std", "Worst-group CPE $\\downarrow$", "CPE"),
              ("width90", None, "90% interval width $\\downarrow$", "width (rad)")]
    for ax, (col, err, title, ylab) in zip(axes, panels):
        for m, (lab, c, mk, al) in sty.items():
            d = low[low.method == m].sort_values("budget")
            ax.plot(d.budget, d[col], color=c, marker=mk, ms=3, lw=1.1, label=lab)
            if err:
                ax.fill_between(d.budget, d[col] - d[err], d[col] + d[err], color=c, alpha=al * 0.55, lw=0)
        ax.set_xlabel("samples / subject")
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_xticks([50, 100, 200])
        ax.grid(alpha=0.22, lw=0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig_budget")
    plt.close(fig)


def build_schematic():
    fig, ax = plt.subplots(figsize=(6.7, 2.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, fc="#f7fafc", ec="#4a5568"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=0.75))

    def txt(x, y, lines, fs=6.0):
        for i, s in enumerate(lines):
            ax.text(x, y - i * 3.5, s, ha="center", va="center", fontsize=fs,
                    fontweight="bold" if i == 0 else "normal")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                     lw=0.7, color="#4a5568"))

    box(1, 13, 15, 13)
    txt(8.5, 21.5, ["input", "eye patches", "+ head pose"], fs=5.8)
    box(20, 13, 18, 13)
    txt(29, 21.5, ["frozen regressor", "$\\hat\\mu(x),\\ \\hat\\sigma(x)$", "(no retraining)"], fs=5.8)
    arrow(16, 19.5, 20, 19.5)

    box(43, 22.5, 30, 15.5, fc="#ebf8ff", ec=C_BLUE)
    txt(58, 34.5, ["global monotone warp", "$q_p=\\hat\\mu+\\hat\\sigma\\,\\Phi^{-1}(R(p))$",
                   "$R$ independent of $x$", "$\\Rightarrow\\ \\tilde\\sigma\\propto\\hat\\sigma$"], fs=5.6)
    box(43, 1.5, 30, 15.5, fc="#fffaf0", ec=C_ORANGE)
    txt(58, 13.5, ["conditional affine (ours)",
                   "$q_p=\\hat\\mu+\\hat\\sigma\\,[c(u)+s(u)\\Phi^{-1}(R(p))]$",
                   "$s=e^{a+bu},\\ \\ c=c_0+du$", "$u=\\mathrm{std}(\\log\\hat\\sigma)$"], fs=5.6)
    arrow(38, 22, 43, 29)
    arrow(38, 17, 43, 10)

    box(77, 22.5, 21.5, 15.5)
    txt(87.7, 34.5, ["ordering preserved", "$\\rho_{\\mathrm{s}}(\\sigma,\\tilde\\sigma)=1$",
                     "EUC unchanged", "fixes marginal only"], fs=5.4)
    box(77, 1.5, 21.5, 15.5)
    txt(87.7, 13.5, ["per-image scale/shift", "ordering intact",
                     "worst-group CPE $\\downarrow$", "accuracy $\\uparrow$"], fs=5.4)
    arrow(73, 30, 77, 30)
    arrow(73, 9, 77, 9)
    save(fig, "fig_schematic")
    plt.close(fig)


def main():
    print("reliability ...")
    build_reliability()
    print("budget ...")
    build_budget()
    print("schematic ...")
    build_schematic()
    print("done ->", OUT)


if __name__ == "__main__":
    main()
