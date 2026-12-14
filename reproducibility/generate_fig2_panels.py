#!/usr/bin/env python3
"""
Generate Main Figure 2 source panels (Fig2A-D) for the
Angolan pediatric SCA hydroxyurea pharmacogenomics manuscript (JGG):
  - Fig2A: Luanda autosomal Manhattan plot (1,263 autosomal variants, GEMMA LRT)
  - Fig2B: Q-Q plot with 95% Beta confidence band
  - Fig2C: Regional association plot across BCL11A (chr2, hg19)
  - Fig2D: Lower-triangle 6x6 LD (r^2) heatmap for the six direct candidates
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import beta as beta_dist, chi2
from repro_config import parser, configure, require_files
from generate_efig1_to_4 import draw_regional

C_BLUE = "#3B7EA1"
C_SLATE_ALT = "#7A9AB0"
C_CORAL = "#D66A5A"
C_INK = "#1E293B"
C_SLATE = "#334155"
C_MUTED = "#94A3B8"
C_GRID = "#E2E8F0"

DIRECT6 = [
    ("rs921067336", "BCL11A"),
    ("rs10209114", "ETAA1"),
    ("rs13109747", "DCHS2"),
    ("rs12500437", "DCHS2"),
    ("rs10017772", "DCHS2"),
    ("rs11754021", "HBS1L"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": C_SLATE,
    "axes.linewidth": 0.75,
    "axes.labelcolor": C_INK,
    "xtick.color": C_SLATE,
    "ytick.color": C_SLATE,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "text.color": C_INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_fig(fig, fig_dir, stem):
    for ext in ("pdf", "svg", "png"):
        kw = {"bbox_inches": "tight", "pad_inches": 0.05, "facecolor": "white"}
        if ext == "png":
            kw["dpi"] = 600
        fig.savefig(fig_dir / f"{stem}.{ext}", **kw)
    plt.close(fig)
    print(f"Saved {stem} (pdf/svg/png)")


def load_autosomal_luanda(data_dir):
    df = pd.read_csv(data_dir / "luanda_pc15.assoc.txt", sep="\t")
    df = df[~df["chr"].astype(str).isin(["X", "Y", "23", "24"])].copy()
    df["chr"] = df["chr"].astype(int)
    df["ps"] = df["ps"].astype(float)
    df["mb"] = df["ps"] / 1e6
    df["neglog10p"] = -np.log10(np.clip(df["p_lrt"].to_numpy(float), 1e-300, 1.0))
    return df.sort_values(["chr", "ps"]).reset_index(drop=True)


def make_fig2a_manhattan(df, fig_dir):
    chr_list = sorted(df["chr"].unique())
    offsets = {}
    ticks, tick_labels = [], []
    cur = 0.0
    gap = 1.8e7
    for ch in chr_list:
        sub = df[df["chr"] == ch]
        cmin, cmax = sub["ps"].min(), sub["ps"].max()
        offsets[ch] = cur - cmin
        span = max(cmax - cmin, 5e6)
        ticks.append(cur + 0.5 * span)
        tick_labels.append(str(ch))
        cur += span + gap

    df = df.copy()
    df["x_cum"] = df.apply(lambda r: r["ps"] + offsets[int(r["chr"])], axis=1)
    lead_ids = [rs for rs, _ in DIRECT6]
    is_lead = df["rs"].isin(lead_ids)

    fig, ax = plt.subplots(figsize=(5.1, 2.35))
    ax.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax.set_axisbelow(True)

    for idx, ch in enumerate(chr_list):
        sub = df[(df["chr"] == ch) & (~is_lead)]
        col = C_BLUE if idx % 2 == 0 else C_SLATE_ALT
        ax.scatter(
            sub["x_cum"], sub["neglog10p"], s=9, color=col,
            alpha=0.78, edgecolors="none", zorder=2,
        )

    ax.axhline(2.0, color=C_MUTED, linestyle="--", linewidth=0.8, zorder=2)

    leads = df[is_lead]
    ax.scatter(leads["x_cum"], leads["neglog10p"], s=95, color=C_CORAL, alpha=0.22, edgecolors="none", zorder=3)
    ax.scatter(leads["x_cum"], leads["neglog10p"], s=30, marker="D", color=C_CORAL, edgecolors=C_INK, linewidth=0.65, zorder=4)

    gene_lookup = dict(DIRECT6)
    offsets_xy = {
        "rs921067336": (0, 0.24, "center"),
        "rs10209114": (0, 0.24, "left"),
        "rs13109747": (-1.2e7, 0.26, "right"),
        "rs12500437": None,  # co-localized with rs13109747
        "rs10017772": (1.2e7, 0.24, "left"),
        "rs11754021": (0, 0.24, "center"),
    }
    for _, r in leads.iterrows():
        rs = r["rs"]
        spec = offsets_xy.get(rs)
        if spec is None:
            continue
        dx, dy, ha = spec
        lbl = f"{gene_lookup[rs]}\n{rs}"
        if rs == "rs13109747":
            lbl = "DCHS2\nrs13109747 / rs12500437"
        ax.text(
            r["x_cum"] + dx, r["neglog10p"] + dy, lbl,
            ha=ha, va="bottom", fontsize=5.3, color=C_INK, linespacing=1.08, zorder=5,
        )

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=5.6)
    ax.set_xlabel("Chromosome", fontsize=7.2)
    ax.set_ylabel(r"$-\log_{10}(P_{\mathrm{LRT}})$", fontsize=7.2)
    ax.set_ylim(0, max(df["neglog10p"].max() + 0.85, 3.6))
    ax.tick_params(axis="y", labelsize=6.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, fig_dir, "Fig2A_Manhattan_Luanda")


def make_fig2b_qq(df, fig_dir):
    p = np.sort(np.clip(df["p_lrt"].to_numpy(float), 1e-300, 1.0))
    n = len(p)
    ranks = np.arange(1, n + 1)
    exp = -np.log10((ranks - 0.5) / n)
    obs = -np.log10(p)
    ci_lo = -np.log10(beta_dist.ppf(0.975, ranks, n - ranks + 1))
    ci_hi = -np.log10(beta_dist.ppf(0.025, ranks, n - ranks + 1))
    lam_gc = float(np.median(chi2.isf(p, df=1)) / chi2.ppf(0.5, df=1))

    fig, ax = plt.subplots(figsize=(2.45, 2.35))
    ax.fill_between(exp, ci_lo, ci_hi, color=C_GRID, alpha=0.85, zorder=1)
    lim = max(exp.max(), obs.max()) + 0.25
    ax.plot([0, lim], [0, lim], color=C_CORAL, linestyle="--", linewidth=0.85, zorder=2)
    ax.scatter(exp, obs, s=10, color=C_BLUE, edgecolors="none", alpha=0.82, zorder=3)
    ax.text(
        0.06, 0.92, rf"$\lambda_{{\mathrm{{GC}}}} = {lam_gc:.2f}$",
        transform=ax.transAxes, fontsize=6.4, color=C_INK, va="top",
    )
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(r"Expected $-\log_{10}(P)$", fontsize=7.0)
    ax.set_ylabel(r"Observed $-\log_{10}(P)$", fontsize=7.0)
    ax.tick_params(labelsize=6.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=C_GRID, linewidth=0.45, alpha=0.6)
    save_fig(fig, fig_dir, "Fig2B_QQ_Luanda")


def make_fig2c_bcl11a(df, fig_dir):
    fig = plt.figure(figsize=(3.55, 2.35))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.8, 1.15], hspace=0.07)
    ax_top = fig.add_subplot(gs[0])
    ax_gene = fig.add_subplot(gs[1], sharex=ax_top)
    draw_regional(
        ax_top, ax_gene, df, chrom=2, xlim=(60.58, 60.78), ylim=(0, 3.45),
        target_gene="BCL11A", gene_span=(60.678, 60.780),
        target_exons=[
            (60.678, 60.681), (60.688, 60.690), (60.716, 60.718),
            (60.772, 60.775), (60.778, 60.780),
        ],
        target_strand="-",
        lead_specs=[
            {"rs": "rs921067336", "tx": 60.706, "ty": 2.88, "ha": "left", "label": "rs921067336"},
        ],
        xticks=[60.60, 60.65, 60.70, 60.75],
    )
    save_fig(fig, fig_dir, "Fig2C_Regional_BCL11A")


def make_fig2d_ld(data_dir, fig_dir):
    geno = pd.concat(
        [pd.read_csv(data_dir / n, sep=r"\s+") for n in ["all.raw", "toal.raw"]],
        ignore_index=True,
    )
    rs_list = [rs for rs, _ in DIRECT6]
    cols = [next(c for c in geno.columns if c.startswith(rs + "_")) for rs in rs_list]
    mat = geno[cols].to_numpy(float)
    n = len(rs_list)
    r2 = np.ones((n, n))
    for i in range(n):
        for j in range(i):
            ok = np.isfinite(mat[:, i]) & np.isfinite(mat[:, j])
            corr = np.corrcoef(mat[ok, i], mat[ok, j])[0, 1]
            r2[i, j] = r2[j, i] = float(corr ** 2)

    cmap = LinearSegmentedColormap.from_list("ld_seq", ["#F8FAFC", "#B8D0DD", "#3B7EA1", "#1E3A5F"])
    fig, ax = plt.subplots(figsize=(2.85, 2.35))
    for i in range(n):
        for j in range(i + 1):
            val = r2[i, j]
            fc = "#F1F5F9" if i == j else cmap(val)
            ax.add_patch(
                Rectangle(
                    (j, n - 1 - i), 1.0, 1.0,
                    facecolor=fc, edgecolor="white", linewidth=0.9, zorder=2,
                )
            )
            if i > j:
                txt_col = "white" if val > 0.55 else C_INK
                ax.text(
                    j + 0.5, n - 1 - i + 0.5, f"{val:.2f}",
                    ha="center", va="center", fontsize=6.0,
                    fontweight="normal", color=txt_col, zorder=3,
                )

    labels = [f"{rs}\n({gene})" for rs, gene in DIRECT6]
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=5.3)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(labels[::-1], fontsize=5.3)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"LD ($r^2$)", fontsize=6.4)
    cb.ax.tick_params(labelsize=5.6)
    save_fig(fig, fig_dir, "Fig2D_LD_Heatmap_6SNPs")


def main():
    args = configure(parser(__doc__).parse_args())
    require_files(args.data_dir, ["luanda_pc15.assoc.txt", "all.raw", "toal.raw"])
    df = load_autosomal_luanda(args.data_dir)
    make_fig2a_manhattan(df, args.figures_dir)
    make_fig2b_qq(df, args.figures_dir)
    make_fig2c_bcl11a(df, args.figures_dir)
    make_fig2d_ld(args.data_dir, args.figures_dir)


if __name__ == "__main__":
    main()
