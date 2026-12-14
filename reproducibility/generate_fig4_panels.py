#!/usr/bin/env python3
"""
Figure 4 Panel A & B Generator (JGG 180 mm Print-Ready, manuscript figure style).

Directly reads per-patient prediction CSVs produced by run_unified_master_analysis.py:
  - oof_predictions_all_models.csv (N = 125 repeated 10x5-fold CV; AUC 0.670 / 0.803 / 0.739 / 0.842 / 0.867)
  - bengo_site_split_predictions.csv (n = 27 Luanda -> Bengo site split; AUC 0.659 / 0.794 / 0.841 / 0.871)

Usage:
  python3 scripts/generate_fig4_panels.py [path_to_results_dir]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from repro_config import parser, configure
from repro_plot_helpers import roc_points, plot_prs_boxes
ROOT=Path(__file__).resolve().parent
RES_DIR=ROOT/'results'
FIG_DIR=ROOT/'figures'
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic",
    "mathtext.bf": "Nimbus Sans:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.edgecolor": "#334155", "axes.linewidth": 0.75, "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155", "ytick.color": "#334155",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "text.color": "#1E293B", "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})

C_SLATE, C_BLUE, C_TEAL, C_GOLD, C_CORAL, C_GRID = "#64748B", "#3B7EA1", "#4CA894", "#D9A74A", "#D66A5A", "#E2E8F0"


def roc_curve_np(y_true, y_score):
    return roc_points(y_true, y_score)


def auc_np(y_true, y_score):
    fpr, tpr = roc_curve_np(y_true, y_score)
    return float(np.trapezoid(tpr, fpr))


def plot_roc(df, specs, title, stem):
    y = df["Responder"].values.astype(int)
    fig, ax = plt.subplots(figsize=(3.35, 3.05))
    ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=0.8, ls=":", zorder=1)
    for col, label, color, ls, lw in specs:
        s = df[col].values.astype(float)
        fpr, tpr = roc_curve_np(y, s)
        auc = auc_np(y, s)
        print(f"  {stem} | {label}: AUC = {auc:.3f}")
        ax.plot(fpr, tpr, color=color, ls=ls, lw=lw, label=f"{label} ({auc:.3f})", zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate (1 − Specificity)", fontsize=7.6)
    ax.set_ylabel("True positive rate (Sensitivity)", fontsize=7.6)
    ax.set_title(title, fontsize=8.0, fontweight="bold", pad=6)
    ax.grid(True, color=C_GRID, lw=0.5, alpha=0.8)
    ax.tick_params(labelsize=6.6)
    leg = ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                    framealpha=0.95, fontsize=5.8, handlelength=1.8, borderpad=0.45, labelspacing=0.35)
    leg.get_frame().set_linewidth(0.55)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}")
    plt.close(fig)


def main():
    global RES_DIR, FIG_DIR
    p=parser(__doc__)
    p.add_argument('legacy_results',nargs='?',type=Path)
    p.add_argument('--prs-scores',type=Path)
    args=configure(p.parse_args())
    RES_DIR=(args.legacy_results or args.results_dir).resolve();FIG_DIR=args.figures_dir
    oof = pd.read_csv(RES_DIR / "oof_predictions_all_models.csv")
    bengo = pd.read_csv(RES_DIR / "bengo_site_split_predictions.csv")

    plot_roc(oof, [
        ("prob_base", "Baseline (HbF + sex + age)", C_SLATE, "-", 1.40),
        ("prob_base_plus_fixed7", "Baseline + 7-variant", C_BLUE, "-", 1.65),
        ("prob_fixed5_dclin", "Δ Clinical (5 traits)", C_GOLD, "-", 1.55),
        ("prob_pool27_plus_dclin", "26-SNP in-fold + Δ Clinical", "#7C6F9E", "--", 1.50),
        ("prob_fixed7_plus_dclin5", "7-variant + Δ Clinical", C_CORAL, "-", 1.85),
    ], "Repeated 10×5-fold CV (N = 125)", "Fig4A_NestedCV_ROC")

    plot_roc(bengo, [
        ("prob_base", "Baseline (HbF + sex + age)", C_SLATE, "-", 1.40),
        ("prob_base_plus_fixed7", "Baseline + 7-variant", C_BLUE, "-", 1.65),
        ("prob_fixed5_dclin", "Δ Clinical (5 traits)", C_GOLD, "-", 1.55),
        ("prob_fixed7_plus_dclin5", "7-variant + Δ Clinical", C_CORAL, "-", 1.85),
    ], "Luanda → Bengo site split (n = 27)", "Fig4B_ExternalSite_ROC")

    score_path=args.prs_scores or RES_DIR/'clean_oof_prs_scores.csv'
    if score_path.is_file():
        fig,axes=plt.subplots(1,2,figsize=(3.5,3.05))
        plot_prs_boxes(axes,args.data_dir,score_path,7)
        for ext in ['pdf','svg','png']:fig.savefig(FIG_DIR/f'Fig4D_OutOfSample_PRS.{ext}')
        plt.close(fig)
    if (FIG_DIR / "Fig4C_Feature_Contribution.png").exists() and (FIG_DIR / "Fig4D_OutOfSample_PRS.png").exists():
        pA, pB = Image.open(FIG_DIR / "Fig4A_NestedCV_ROC.png"), Image.open(FIG_DIR / "Fig4B_ExternalSite_ROC.png")
        pC, pD = Image.open(FIG_DIR / "Fig4C_Feature_Contribution.png"), Image.open(FIG_DIR / "Fig4D_OutOfSample_PRS.png")
        fig, axes = plt.subplots(2, 2, figsize=(7.09, 6.2), dpi=300)
        for ax, img, lbl in zip(axes.flat, [pA, pB, pC, pD], ["A", "B", "C", "D"]):
            ax.imshow(img); ax.axis("off")
            ax.text(0.01, 0.99, lbl, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color="#0F172A")
        plt.subplots_adjust(wspace=0.04, hspace=0.06, left=0.01, right=0.99, top=0.99, bottom=0.01)
        fig.savefig(FIG_DIR / "Fig4_Composite_Preview.png", dpi=300)
        fig.savefig(FIG_DIR / "Fig4_Composite.pdf", dpi=300)
        plt.close(fig)
    print("Synced Fig 4A/4B panels directly from master predictions.")


if __name__ == "__main__":
    main()
