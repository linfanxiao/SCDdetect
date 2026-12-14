#!/usr/bin/env python3
"""
Generate publication-grade Supplemental eFigure 1 to eFigure 4 for the
Angolan pediatric SCA hydroxyurea pharmacogenomics manuscript (JGG).

Visual DNA: Consistent with Main Figures 1-4 (manuscript palette).
Output: 180 mm double-column print-ready PDF, SVG, and 600 dpi PNG.
"""

from pathlib import Path
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Patch
from scipy.stats import mannwhitneyu

from scipy.optimize import minimize
from scipy.special import expit

def compute_external_bengo_5snp_prs():
    lu = pd.read_csv(RAW_DIR / "all.raw", sep=r"\s+")
    be = pd.read_csv(RAW_DIR / "toal.raw", sep=r"\s+")
    cols = ["rs921067336_T", "rs10209114_T", "rs13109747_T", "rs10017772_C", "rs11754021_G"]
    y_lu = (lu["PHENOTYPE"] == 2).astype(float).values
    y_be = (be["PHENOTYPE"] == 2).astype(int).values
    X_lu = lu[cols].fillna(lu[cols].mean()).values.astype(float)
    X_be = be[cols].fillna(lu[cols].mean()).values.astype(float)
    mu, sd = X_lu.mean(0), X_lu.std(0)
    sd[sd < 1e-8] = 1.0
    X_tr = (X_lu - mu) / sd
    n, p_dim = X_tr.shape
    def loss_grad(w):
        z = w[0] + X_tr @ w[1:]
        prob = np.clip(expit(z), 1e-12, 1 - 1e-12)
        ll = -np.mean(y_lu * np.log(prob) + (1 - y_lu) * np.log(1 - prob))
        reg = 0.5 * (2.0 / n) * np.sum(w[1:] ** 2)
        diff = (prob - y_lu) / n
        return ll + reg, np.concatenate([[np.sum(diff)], X_tr.T @ diff + (2.0 / n) * w[1:]])
    w = minimize(loss_grad, np.zeros(p_dim + 1), jac=True, method="L-BFGS-B").x
    prs_be = ((X_be - mu) / sd) @ w[1:]
    return pd.DataFrame({"Responder": y_be, "OOF_PRS_5_SNP_Direct_Dedup": prs_be})

# -------------------------------------------------------------------------
# Global Manuscript figure style (Consistent with Main Fig 1-4)
# -------------------------------------------------------------------------
C_BLUE = "#3B7EA1"       # Responder / primary data / 1st batch
C_BLUE_SOFT = "#B8D0DD"  # Soft Slate Blue fill
C_TEAL = "#4CA894"       # Sage Teal (secondary / overlap)
C_TEAL_SOFT = "#BFE0D7"  # Soft Sage Teal fill
C_GOLD = "#D9A74A"       # Non-/Poor / 2nd batch
C_GOLD_SOFT = "#EFE0BE"  # Soft Honey Gold fill
C_CORAL = "#D66A5A"      # Replicated lead variants / highlight
C_INK = "#1E293B"        # Primary dark ink
C_SLATE = "#334155"      # Axes & ticks
C_MUTED = "#94A3B8"      # Secondary neighbor genes / reference lines
C_GRID = "#E2E8F0"       # Subtle gridlines
C_BAND = "#F4F6F9"       # Gene-body highlight band

FS_LABEL = 7.4
FS_TICK = 6.5
FS_ANNO = 6.3
FS_PANEL = 10.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": C_SLATE,
    "axes.linewidth": 0.75,
    "axes.labelcolor": C_INK,
    "xtick.color": C_SLATE,
    "ytick.color": C_SLATE,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "text.color": C_INK,
})

from repro_config import parser, configure, select_fixed7
from repro_plot_helpers import make_prs_figure, roc_points
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'data'
TBL_DIR = ROOT / 'results'
FIG_DIR = ROOT / 'figures'
DATA_DIR = TBL_DIR
PRS_SCORES = RAW_DIR / 'clean_oof_prs_scores.csv'



def save_fig(fig, stem):
    for ext in ("pdf", "svg", "png"):
        kw = {"bbox_inches": "tight", "pad_inches": 0.06, "facecolor": "white"}
        if ext == "png":
            kw["dpi"] = 600
        fig.savefig(FIG_DIR / f"{stem}.{ext}", **kw)
    plt.close(fig)
    print(f"Saved {stem} (pdf/svg/png)")


def draw_venn_2batch(ax, n1, p1, n_ov, p_ov, n2, p2, label_left=True, facet_title=None):
    """Draw a clean vertical two-circle Venn diagram in CKD soft dual-tone palette."""
    r = 0.52
    cy1, cy2 = 0.27, -0.27

    # Soft translucent circles (blend cleanly in the overlap lens)
    c1 = Circle((0, cy1), r, facecolor=C_BLUE_SOFT, alpha=0.72, edgecolor=C_BLUE, linewidth=1.1, zorder=2)
    c2 = Circle((0, cy2), r, facecolor=C_GOLD_SOFT, alpha=0.72, edgecolor=C_GOLD, linewidth=1.1, zorder=3)
    ax.add_patch(c1)
    ax.add_patch(c2)
    # Crisp dark-ink outer strokes so both circles read clearly over the overlap
    ax.add_patch(Circle((0, cy1), r, facecolor="none", edgecolor=C_INK, linewidth=0.75, zorder=4))
    ax.add_patch(Circle((0, cy2), r, facecolor="none", edgecolor=C_INK, linewidth=0.75, zorder=4))

    ax.text(0, 0.44, f"{n1}\n({p1}%)", ha="center", va="center", fontsize=6.6, color=C_INK, linespacing=1.15, zorder=5)
    ax.text(0, 0.00, f"{n_ov}\n({p_ov}%)", ha="center", va="center", fontsize=6.6, color=C_INK, linespacing=1.15, zorder=5)
    ax.text(0, -0.44, f"{n2}\n({p2}%)", ha="center", va="center", fontsize=6.6, color=C_INK, linespacing=1.15, zorder=5)

    if label_left:
        ax.text(-0.60, 0.42, "1st batch\n(Luanda)", ha="right", va="center", fontsize=6.6, color=C_INK, linespacing=1.15)
        ax.text(-0.60, -0.42, "2nd batch\n(Bengo)", ha="right", va="center", fontsize=6.6, color=C_INK, linespacing=1.15)

    if facet_title:
        ax.text(0, 0.90, facet_title, ha="center", va="bottom", fontsize=7.5, color=C_INK)

    ax.set_aspect("equal")
    ax.set_xlim(-1.18 if label_left else -0.66, 0.66)
    ax.set_ylim(-0.88, 1.05 if facet_title else 0.90)
    ax.axis("off")


def draw_regional(ax_top, ax_gene, p15, chrom, xlim, ylim, target_gene, gene_span,
                  target_exons, target_strand, lead_specs, neighbor_genes=None, xticks=None):
    """Exact Fig 2C BCL11A regional association template."""
    sub = p15[(p15["chr"] == chrom) & (p15["mb"] >= xlim[0]) & (p15["mb"] <= xlim[1])].copy()
    sub["neglog10p"] = -np.log10(np.clip(sub["p_lrt"].values, 1e-300, 1.0))
    lead_ids = [s["rs"] for s in lead_specs]
    is_lead = sub["rs"].isin(lead_ids)

    g_start, g_end = gene_span
    ax_top.axvspan(g_start, g_end, facecolor=C_BAND, edgecolor="none", zorder=0)
    ax_top.yaxis.grid(True, linestyle="--", linewidth=0.5, color=C_GRID, zorder=1)
    ax_top.set_axisbelow(True)

    bg = sub.loc[~is_lead]
    if len(bg) > 0:
        w = np.clip(bg["neglog10p"].values / 2.0, 0.0, 1.0)
        bg_sizes = 10.0 + 10.0 * w
        rgb_blue = matplotlib.colors.to_rgb(C_BLUE)
        bg_rgba = np.column_stack([
            np.full(len(bg), rgb_blue[0]),
            np.full(len(bg), rgb_blue[1]),
            np.full(len(bg), rgb_blue[2]),
            0.46 + 0.44 * w,
        ])
        ax_top.scatter(
            bg["mb"], bg["neglog10p"], s=bg_sizes, marker="o", c=bg_rgba,
            edgecolors="white", linewidth=0.22, zorder=3,
        )

    ax_top.axhline(2.0, color=C_MUTED, linestyle="--", linewidth=0.8, zorder=2)

    ld_df = sub.loc[is_lead]
    ax_top.scatter(ld_df["mb"], ld_df["neglog10p"], s=105, color=C_CORAL, alpha=0.22, edgecolors="none", zorder=4)
    ax_top.scatter(ld_df["mb"], ld_df["neglog10p"], s=34, marker="D", color=C_CORAL,
                   edgecolors=C_INK, linewidth=0.72, zorder=5)

    for sp in lead_specs:
        row = sub.loc[sub["rs"] == sp["rs"]]
        if len(row) == 0:
            continue
        lx = float(row["mb"].iloc[0])
        ly = float(row["neglog10p"].iloc[0])
        tx, ty = sp["tx"], sp["ty"]
        ha = sp.get("ha", "left")
        # Clean L-shaped or straight subtle leader
        ax_top.plot([lx, tx], [ly, ty], color="#64748B", lw=0.6, zorder=4)
        ax_top.text(
            tx + (0.004 if ha == "left" else -0.004), ty, sp["label"],
            ha=ha, va="center", fontsize=6.1, color=C_INK, linespacing=1.12, zorder=6,
        )

    ax_top.set_ylabel(r"$-\log_{10}(P)$", fontsize=FS_LABEL)
    ax_top.set_xlim(*xlim)
    ax_top.set_ylim(*ylim)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.tick_params(axis="y", labelsize=FS_TICK)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.tick_params(axis="x", length=0)

    # Exon/intron gene track
    ax_gene.axvspan(g_start, g_end, facecolor=C_BAND, edgecolor="none", zorder=0)
    y_t = 0.34
    ax_gene.plot([g_start, g_end], [y_t, y_t], color=C_SLATE, lw=0.95, zorder=2)
    span_len = g_end - g_start
    n_chev = max(2, min(6, int(span_len / 0.03)))
    dx = (xlim[1] - xlim[0]) * 0.009
    for xm in np.linspace(g_start + 0.14 * span_len, g_end - 0.14 * span_len, n_chev):
        if target_strand == "-":
            ax_gene.plot([xm + dx, xm, xm + dx], [y_t + 0.07, y_t, y_t - 0.07], color="#64748B", lw=0.58, zorder=2)
        else:
            ax_gene.plot([xm - dx, xm, xm - dx], [y_t + 0.07, y_t, y_t - 0.07], color="#64748B", lw=0.58, zorder=2)
    min_w = (xlim[1] - xlim[0]) * 0.0085
    for e0, e1 in target_exons:
        ax_gene.add_patch(Rectangle(
            (e0, y_t - 0.18), max(e1 - e0, min_w), 0.36,
            facecolor=C_BLUE, edgecolor="#1F4E6A", lw=0.42, zorder=3,
        ))
    ax_gene.text((g_start + g_end) / 2, 0.78, rf"$\mathit{{{target_gene}}}$",
                 ha="center", va="center", fontsize=6.8, color=C_INK)

    if neighbor_genes:
        for ng in neighbor_genes:
            ns, ne = ng["span"]
            ny = ng.get("y", 0.34)
            ax_gene.plot([ns, ne], [ny, ny], color=C_MUTED, lw=0.8, zorder=2)
            for e0, e1 in ng["exons"]:
                ax_gene.add_patch(Rectangle(
                    (e0, ny - 0.13), max(e1 - e0, min_w * 0.8), 0.26,
                    facecolor="#CBD5E1", edgecolor="#64748B", lw=0.38, zorder=3,
                ))
            ax_gene.text(ng.get("lx", (ns + ne) / 2), ng.get("ly", 0.78),
                         rf"$\mathit{{{ng['name']}}}$", ha="center", va="center",
                         fontsize=6.0, color="#64748B")

    ax_gene.set_ylim(0.0, 1.05)
    ax_gene.set_yticks([])
    ax_gene.spines["top"].set_visible(False)
    ax_gene.spines["right"].set_visible(False)
    ax_gene.spines["left"].set_visible(False)
    if xticks is not None:
        ax_gene.set_xticks(xticks)
    ax_gene.tick_params(axis="x", labelsize=FS_TICK)
    ax_gene.set_xlabel(f"Chromosome {chrom} position (Mb, hg19)", fontsize=FS_LABEL)


# =========================================================================
# eFigure 1: 2-Batch Venn Diagram (A) + DCHS2 (B), ETAA1 (C), HBS1L (D)
# =========================================================================
def make_efigure1():
    p15 = pd.read_csv(RAW_DIR / "luanda_pc15.assoc.txt", sep=r"\s+")
    p15 = p15[~p15["chr"].astype(str).isin(["X", "Y", "23", "24"])].copy()
    p15["chr"] = p15["chr"].astype(int)
    p15["mb"] = p15["ps"] / 1e6

    fig = plt.figure(figsize=(7.08, 5.20))  # 180 mm wide
    outer = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.34)

    # Panel A: Site-stratified GEMMA effect-size concordance (Luanda pc15 vs Bengo pc0)
    ax_a = fig.add_subplot(outer[0, 0])
    et1_df = pd.read_csv(TBL_DIR / "etable2_gemma_site_comparison.csv")
    et1_df = select_fixed7(et1_df)
    ax_a.axhline(0, color=C_MUTED, lw=0.7, ls="--", zorder=1)
    ax_a.axvline(0, color=C_MUTED, lw=0.7, ls="--", zorder=1)
    ax_a.plot([-0.6, 0.6], [-0.6, 0.6], color=C_GRID, lw=0.8, ls=":", zorder=1)
    for _, r in et1_df.iterrows():
        conc = (r["Direction_Concordance"] == "Concordant")
        col = C_BLUE if conc else C_CORAL
        mk = "o" if conc else "D"
        ax_a.errorbar(
            r["Luanda_GEMMA_Beta"], r["Bengo_GEMMA_pc0_Beta"],
            xerr=r["Luanda_GEMMA_SE"], yerr=r["Bengo_GEMMA_pc0_SE"],
            fmt=mk, color=col, ecolor=col, elinewidth=0.75, capsize=2.0,
            markersize=4.5, markeredgecolor=C_INK, markeredgewidth=0.5, zorder=4
        )
    lbl_offsets = {
        "rs921067336": (-0.03, -0.16, "right"),
        "rs10209114": (-0.01, 0.18, "center"),
        "rs13109747": (0.05, -0.06, "left"),
        "rs10017772": (0.05, -0.09, "left"),
        "rs11754021": (0.03, 0.15, "center"),
        "rs16966563": (-0.05, 0.15, "right"),
        "rs34198557": (-0.04, 0.11, "right"),
    }
    for _, r in et1_df.iterrows():
        dx, dy, ha = lbl_offsets[r["SNP"]]
        ax_a.text(
            r["Luanda_GEMMA_Beta"] + dx, r["Bengo_GEMMA_pc0_Beta"] + dy,
            f"{r['Gene']}\n({r['SNP']})", fontsize=5.4, color=C_INK, ha=ha, va="center", linespacing=1.05, zorder=5
        )
    ax_a.set_xlim(-0.62, 0.68)
    ax_a.set_ylim(-0.52, 0.62)
    ax_a.set_xlabel(r"Luanda GEMMA $\beta$ ($n = 98$, pc15)", fontsize=FS_LABEL)
    ax_a.set_ylabel(r"Bengo GEMMA $\beta$ ($n = 27$, pc0)", fontsize=FS_LABEL)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.tick_params(labelsize=FS_TICK)
    ax_a.grid(True, color=C_GRID, lw=0.45, alpha=0.7)
    ax_a.text(-0.18, 1.04, "A", transform=ax_a.transAxes, fontsize=FS_PANEL, fontweight="normal", va="bottom", ha="left")

    # Panel B: DCHS2 (chr4)
    gs_b = outer[0, 1].subgridspec(2, 1, height_ratios=[3.9, 1.15], hspace=0.07)
    ax_b_top = fig.add_subplot(gs_b[0])
    ax_b_gene = fig.add_subplot(gs_b[1], sharex=ax_b_top)
    draw_regional(
        ax_b_top, ax_b_gene, p15, chrom=4, xlim=(155.08, 155.53), ylim=(0, 3.60),
        target_gene="DCHS2", gene_span=(155.154, 155.412),
        target_exons=[(155.154, 155.158), (155.182, 155.186), (155.220, 155.224),
                      (155.243, 155.247), (155.286, 155.290), (155.340, 155.344), (155.408, 155.412)],
        target_strand="-",
        lead_specs=[
            {"rs": "rs13109747", "tx": 155.215, "ty": 2.75, "ha": "right", "label": "rs13109747\nrs12500437"},
            {"rs": "rs10017772", "tx": 155.325, "ty": 2.55, "ha": "left", "label": "rs10017772"},
        ],
        neighbor_genes=[
            {"name": "PLRG1", "span": (155.442, 155.485), "exons": [(155.442, 155.446), (155.465, 155.469), (155.481, 155.485)],
             "y": 0.34, "lx": 155.464, "ly": 0.78},
        ],
        xticks=[155.1, 155.2, 155.3, 155.4, 155.5],
    )
    ax_b_top.text(-0.18, 1.04, "B", transform=ax_b_top.transAxes, fontsize=FS_PANEL, fontweight="normal", va="bottom", ha="left")

    # Panel C: ETAA1 (chr2)
    gs_c = outer[1, 0].subgridspec(2, 1, height_ratios=[3.9, 1.15], hspace=0.07)
    ax_c_top = fig.add_subplot(gs_c[0])
    ax_c_gene = fig.add_subplot(gs_c[1], sharex=ax_c_top)
    draw_regional(
        ax_c_top, ax_c_gene, p15, chrom=2, xlim=(67.53, 67.72), ylim=(0, 3.15),
        target_gene="ETAA1", gene_span=(67.624, 67.638),
        target_exons=[(67.624, 67.626), (67.629, 67.631), (67.635, 67.638)],
        target_strand="+",
        lead_specs=[
            {"rs": "rs10209114", "tx": 67.648, "ty": 2.66, "ha": "left", "label": "rs10209114"},
        ],
        xticks=[67.55, 67.60, 67.65, 67.70],
    )
    ax_c_top.text(-0.18, 1.04, "C", transform=ax_c_top.transAxes, fontsize=FS_PANEL, fontweight="normal", va="bottom", ha="left")

    # Panel D: HBS1L (chr6)
    gs_d = outer[1, 1].subgridspec(2, 1, height_ratios=[3.9, 1.15], hspace=0.07)
    ax_d_top = fig.add_subplot(gs_d[0])
    ax_d_gene = fig.add_subplot(gs_d[1], sharex=ax_d_top)
    draw_regional(
        ax_d_top, ax_d_gene, p15, chrom=6, xlim=(135.19, 135.54), ylim=(0, 3.35),
        target_gene="HBS1L", gene_span=(135.281, 135.376),
        target_exons=[(135.281, 135.285), (135.298, 135.302), (135.318, 135.322),
                      (135.342, 135.346), (135.371, 135.376)],
        target_strand="-",
        lead_specs=[
            {"rs": "rs11754021", "tx": 135.270, "ty": 2.65, "ha": "right", "label": "rs11754021"},
        ],
        neighbor_genes=[
            {"name": "ALDH8A1", "span": (135.238, 135.271), "exons": [(135.238, 135.242), (135.254, 135.258), (135.267, 135.271)],
             "y": 0.34, "lx": 135.250, "ly": 0.78},
        ],
        xticks=[135.2, 135.3, 135.4, 135.5],
    )
    ax_d_top.text(-0.18, 1.04, "D", transform=ax_d_top.transAxes, fontsize=FS_PANEL, fontweight="normal", va="bottom", ha="left")

    save_fig(fig, "eFigure1_GEMMA_Concordance_and_Regional")


# =========================================================================
# eFigure 2: Genotype Count Grouped Barplots (All 8 Panel Variants, N=125)
# =========================================================================
def make_efigure2():
    chi = pd.read_csv(TBL_DIR / "fixed_chi_square_8snps.csv")
    geno_labels = {
        "rs921067336": ["TA/TA", "TA/T", "T/T"],
        "rs10209114":  ["CC", "CT", "TT"],
        "rs13109747":  ["CC", "CT", "TT"],
        "rs12500437":  ["GG", "GT", "TT"],
        "rs10017772":  ["TT", "TC", "CC"],
        "rs11754021":  ["AA", "AG", "GG"],
        "rs34198557":  ["CC", "CT", "TT"],
        "rs16966563":  ["TT", "TC", "CC"],
    }
    gene_map = {
        "rs921067336": "BCL11A", "rs10209114": "ETAA1", "rs13109747": "DCHS2",
        "rs12500437": "DCHS2", "rs10017772": "DCHS2", "rs11754021": "HBS1L",
        "rs34198557": "EML1", "rs16966563": "NOS2",
    }

    rows_export = []
    fig, axes = plt.subplots(2, 4, figsize=(7.08, 4.15))
    plt.subplots_adjust(wspace=0.34, hspace=0.46, top=0.88, bottom=0.11, left=0.08, right=0.98)

    for idx, (_, row) in enumerate(chi.iterrows()):
        ax = axes[idx // 4, idx % 4]
        snp = row["SNP"]
        nr = ast.literal_eval(row["NonResp_0_1_2"])
        rp = ast.literal_eval(row["Resp_0_1_2"])
        c_nr = [nr.get(0, 0), nr.get(1, 0), nr.get(2, 0)]
        c_rp = [rp.get(0, 0), rp.get(1, 0), rp.get(2, 0)]
        if sum(c_nr)!=50 or sum(c_rp)!=75:
            raise ValueError('Genotype denominators differ from the approved response groups for '+snp)
        g_labs = geno_labels[snp]

        for k in range(3):
            rows_export.append({
                "SNP": snp, "Gene": gene_map[snp], "Genotype": g_labs[k],
                "Non_Poor_Count": c_nr[k], "Responder_Count": c_rp[k],
            })

        x = np.arange(3)
        w = 0.36
        ax.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
        ax.set_axisbelow(True)
        ax.bar(x - w / 2, np.asarray(c_nr)*100.0/50, width=w, color=C_GOLD, edgecolor=C_INK, linewidth=0.45, zorder=3, label="Non-/Poor")
        ax.bar(x + w / 2, np.asarray(c_rp)*100.0/75, width=w, color=C_BLUE, edgecolor=C_INK, linewidth=0.45, zorder=3, label="Responder")

        ymax = max(max(c_nr), max(c_rp))
        ax.set_ylim(0, 105)
        ax.set_yticks([0,25,50,75,100])
        ax.set_xticks(x)
        ax.set_xticklabels(g_labs, fontsize=6.2)
        ax.tick_params(axis="y", labelsize=6.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(rf"{snp} ($\mathit{{{gene_map[snp]}}}$)", fontsize=6.8, pad=4, color=C_INK)
        if idx % 4 == 0:
            ax.set_ylabel("Proportion of patients (%)", fontsize=7.0)
        if idx // 4 == 1:
            ax.set_xlabel("Genotype", fontsize=6.8, labelpad=3)

    handles = [
        Patch(facecolor=C_GOLD, edgecolor=C_INK, linewidth=0.5, label="Non-/Poor (n = 50)"),
        Patch(facecolor=C_BLUE, edgecolor=C_INK, linewidth=0.5, label="Responder (n = 75)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncol=2, frameon=False, fontsize=7.2, handlelength=1.2)

    pd.DataFrame(rows_export).to_csv(DATA_DIR / "eFigure2_genotype_counts_N125.csv", index=False)
    save_fig(fig, "eFigure2_Genotype_Barplots")


# =========================================================================
# eFigure 3: Five-fold 5-Variant Direct PRS Evaluation (A + B)
# =========================================================================
def make_efigure3():
    make_prs_figure(plt, RAW_DIR, PRS_SCORES, 5, save_fig)


# =========================================================================
# eFigure 4: 5-Trait Cross-Validated SNP Venn Diagrams (2+3 Layout)
# =========================================================================
def make_efigure4():
    # Top circle (blue) = Luanda (n=98, pc15); Bottom circle (gold) = Bengo (n=27, pc15)
    traits = []
    sources = ROOT / 'table_source_data'
    for name, slug in [('Hb','Hb'),('MCV','VGM'),('MCH','HGM'),('WBC','WBC'),('Reticulocytes','RETIC')]:
        lu = pd.read_csv(sources / f'Luanda_{slug}_posHU.assoc.txt', sep='\t')
        be = pd.read_csv(sources / f'Bengo_{slug}_posHU.assoc.txt', sep='\t')
        a=set(lu.loc[lu.p_lrt < .01,'rs']); b=set(be.loc[be.p_lrt < .01,'rs'])
        n1,nov,n2=len(a-b),len(a&b),len(b-a); total=len(a|b)
        traits.append((name,n1,round(100*n1/total),nov,round(100*nov/total),n2,round(100*n2/total)))
    pd.DataFrame(
        traits, columns=["Trait", "Batch1_Only_N", "Batch1_Pct", "Shared_N", "Shared_Pct", "Batch2_Only_N", "Batch2_Pct"]
    ).to_csv(DATA_DIR / "eFigure4_5trait_venn_counts.csv", index=False)

    fig = plt.figure(figsize=(6.40, 4.35))
    # Top row: 2 centered Venns; Bottom row: 3 evenly spaced Venns
    pos_top = [(0.22, 0.50, 0.26, 0.39), (0.54, 0.50, 0.26, 0.39)]
    pos_bot = [(0.08, 0.05, 0.26, 0.39), (0.38, 0.05, 0.26, 0.39), (0.68, 0.05, 0.26, 0.39)]
    positions = pos_top + pos_bot

    for i, (tname, n1, p1, nov, pov, n2, p2) in enumerate(traits):
        ax = fig.add_axes(positions[i])
        draw_venn_2batch(ax, n1, p1, nov, pov, n2, p2, label_left=False, facet_title=tname)

    handles = [
        Patch(facecolor=C_BLUE_SOFT, edgecolor=C_INK, linewidth=0.7, label="Luanda (n = 98, pc15)"),
        Patch(facecolor=C_GOLD_SOFT, edgecolor=C_INK, linewidth=0.7, label="Bengo (n = 26–27, pc15)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.985),
               ncol=2, frameon=False, fontsize=7.4, handlelength=1.2)

    save_fig(fig, "eFigure4_FiveTraits_Venn")


def main():
    global RAW_DIR, TBL_DIR, FIG_DIR, DATA_DIR, PRS_SCORES
    p=parser(__doc__)
    p.add_argument('--figures',nargs='+',type=int,choices=range(1,5),default=list(range(1,5)))
    p.add_argument('--prs-scores',type=Path)
    args=configure(p.parse_args())
    RAW_DIR=args.data_dir;TBL_DIR=args.results_dir;DATA_DIR=TBL_DIR;FIG_DIR=args.figures_dir
    PRS_SCORES=(args.prs_scores or TBL_DIR/'clean_oof_prs_scores.csv').resolve()
    for n in args.figures:
        globals()[f'make_efigure{n}']()


if __name__ == '__main__':
    main()
