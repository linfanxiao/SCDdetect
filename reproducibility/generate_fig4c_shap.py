#!/usr/bin/env python3
"""Regenerate Fig 4C using exact Ridge (lambda = 2.0) linear SHAP values matching the primary model."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image

from repro_config import parser, configure
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.edgecolor": "#334155", "axes.linewidth": 0.75, "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155", "ytick.color": "#334155",
    "text.color": "#1E293B", "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})

def main():
    args=configure(parser(__doc__).parse_args())
    DATA_DIR=args.data_dir;FIG4_DIR=args.figures_dir;RES_DIR=args.results_dir
    geno = pd.read_csv(DATA_DIR / "full_panel_125x_genotypes.csv")
    iids = geno["IID"].values
    y = geno["Responder"].values.astype(int)
    d18 = pd.read_csv(DATA_DIR / "clean_delta_18traits.csv").set_index("IID").loc[iids]

    snps7 = ["rs921067336", "rs10209114", "rs13109747", "rs10017772", "rs11754021", "rs16966563", "rs34198557"]
    clin5 = ["Hb", "MCV", "MCH", "WBC", "RETIC"]
    disp_names = [
        "rs921067336 (BCL11A)", "rs10209114 (ETAA1)", "rs13109747 (DCHS2)",
        "rs10017772 (DCHS2)", "rs11754021 (HBS1L)", "rs16966563 (NOS2)",
        "rs34198557 (EML1)", "ΔHb", "ΔMCV", "ΔMCH", "ΔWBC", "ΔReticulocytes"
    ]
    X = np.hstack([geno[snps7].values.astype(float), d18[clin5].values.astype(float)])
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)

    n, p = Xs.shape
    Xb = np.column_stack([np.ones(n), Xs])
    def obj(w):
        z = np.clip(Xb @ w, -30, 30)
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * (2.0 / n) * np.sum(w[1:]**2)
        ph = 1.0 / (1.0 + np.exp(-z))
        g = (Xb.T @ (ph - y)) / n
        g[1:] += (2.0 / n) * w[1:]
        return loss, g

    w = minimize(obj, np.zeros(p + 1), jac=True, method="L-BFGS-B").x[1:]
    shap_abs = np.mean(np.abs(Xs * w[None, :]), axis=0)
    pct = 100.0 * shap_abs / shap_abs.sum()

    pd.DataFrame({'Feature': disp_names, 'Mean_absolute_SHAP': shap_abs, 'Contribution_percent': pct}).to_csv(
        RES_DIR / 'fig4c_shap_full_precision.csv', index=False, float_format='%.17g')

    # Top 10 features sorted descending (matching original 10-bar layout)
    order = np.argsort(-pct)[:10]
    top_names = [disp_names[i] for i in order]
    top_vals = [pct[i] for i in order]

    # Manuscript gradient colormap matching existing Fig 4C
    cmap = LinearSegmentedColormap.from_list("ckd_grad", ["#D66A5A", "#D9A74A", "#4CA894", "#3B7EA1"])
    norm = Normalize(vmin=min(top_vals), vmax=max(top_vals))
    colors = [cmap(norm(v)) for v in top_vals]

    fig, ax = plt.subplots(figsize=(3.55, 3.05))
    y_pos = np.arange(len(top_names))[::-1]
    ax.barh(y_pos, top_vals, height=0.68, color=colors, edgecolor="none", zorder=3)
    ax.set_xlim(max(top_vals) * 1.12, 0)  # Right-aligned bars matching original Fig 4C DNA
    ax.yaxis.tick_right()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=6.2, color="#1E293B")
    ax.set_xlabel("Mean |SHAP| contribution (%)", fontsize=7.4)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.tick_params(axis="y", length=2.2, pad=3)
    ax.grid(axis="x", color="#E2E8F0", lw=0.45, alpha=0.8, zorder=0)

    # Polar rose inset in lower-left matching original Fig 4C
    ax_in = fig.add_axes([0.07, 0.14, 0.34, 0.38], aspect="equal")
    ax_in.axis("off")
    n_w = len(top_vals)
    angles = np.linspace(90, -270, n_w + 1)
    r_inner = 0.28
    r_max = 0.85
    for k in range(n_w):
        r_out = r_inner + (r_max - r_inner) * (top_vals[k] / max(top_vals))
        w_patch = Wedge((0, 0), r_out, angles[k + 1] + 2.5, angles[k] - 2.5, width=r_out - r_inner,
                        facecolor=colors[k], edgecolor="white", linewidth=0.6)
        ax_in.add_patch(w_patch)
        ang_mid = np.deg2rad(0.5 * (angles[k] + angles[k + 1]))
        rt = r_out + 0.15
        ax_in.text(rt * np.cos(ang_mid), rt * np.sin(ang_mid), f"{top_vals[k]:.1f}%",
                   ha="center", va="center", fontsize=4.8, color="#1E293B")
    ax_in.set_xlim(-1.18, 1.18)
    ax_in.set_ylim(-1.18, 1.18)

    # Slim colorbar on left
    cax = fig.add_axes([0.015, 0.14, 0.022, 0.64])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([])
    cax.set_ylabel("Contribution (%)", fontsize=6.6, labelpad=4)

    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG4_DIR / f"Fig4C_Feature_Contribution.{ext}")
    plt.close(fig)


    print('Regenerated Figure 4C and its full-precision feature contributions.')

if __name__ == '__main__':
    main()
