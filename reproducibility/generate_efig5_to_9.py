#!/usr/bin/env python3
"""
Generate publication-grade Supplemental eFigure 5 to eFigure 9 for the
Angolan pediatric SCA hydroxyurea pharmacogenomics manuscript (JGG).

Visual DNA: Consistent with Main Figures 1-4 & eFigure 1-4 (manuscript palette).
Methodology: Repeated-CV, zero-SMOTE, zero 1.5xIQR outlier deletion, exact DeLong 95% CI.
Output: 180 mm double-column print-ready PDF, SVG, and 600 dpi PNG.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import mannwhitneyu

# -------------------------------------------------------------------------
# Global Manuscript figure style (Consistent with Main Fig 1-4 & eFig 1-4)
# -------------------------------------------------------------------------
C_BLUE = "#3B7EA1"       # Responder / Ridge / MCV
C_BLUE_SOFT = "#B8D0DD"  # Pre Responder / soft fill
C_TEAL = "#4CA894"       # AUC / SVM / MCH
C_GOLD = "#D9A74A"       # Non-/Poor / Random forest / WBC
C_GOLD_SOFT = "#EFE0BE"  # Pre Non-/Poor / soft fill
C_CORAL = "#D66A5A"      # LASSO / Hb
C_PLUM = "#7C6F9E"       # Reticulocytes (exact Fig 3A/3B 5th trait color)
C_INK = "#1E293B"
C_SLATE = "#334155"
C_MUTED = "#94A3B8"
C_GRID = "#E2E8F0"

FS_LABEL = 7.4
FS_TICK = 6.5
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


# -------------------------------------------------------------------------
# Exact ROC, DeLong 95% CI, and Youden Threshold Helpers
# -------------------------------------------------------------------------
def roc_curve_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    distinct = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    tpr = np.r_[0.0, tps / tps[-1]]
    fpr = np.r_[0.0, fps / fps[-1]]
    thresh = np.r_[np.inf, s_sorted[thresh_idx]]
    return fpr, tpr, thresh


def delong_auc_ci(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)
    comp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    auc = float(comp.mean())
    v10 = comp.mean(axis=1)
    v01 = comp.mean(axis=0)
    var = (np.var(v10, ddof=1) / m if m > 1 else 0.0) + (np.var(v01, ddof=1) / n if n > 1 else 0.0)
    se = float(np.sqrt(max(var, 0.0)))
    lo = max(0.0, auc - 1.96 * se)
    hi = min(1.0, auc + 1.96 * se)
    return auc, lo, hi


def fmt_p(p):
    return "P < 0.001" if p < 0.001 else f"P = {p:.3f}"


# -------------------------------------------------------------------------
# Pure NumPy/SciPy Five-fold ML Engines (Ridge, LASSO, SVM, Random Forest)
# -------------------------------------------------------------------------
def impute_and_scale(X_tr, X_te):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X_tr_i = np.where(np.isnan(X_tr), med, X_tr)
    X_te_i = np.where(np.isnan(X_te), med, X_te)
    mu = X_tr_i.mean(axis=0)
    sd = X_tr_i.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (X_tr_i - mu) / sd, (X_te_i - mu) / sd


def fit_ridge(X, y, lam=2.0):
    n, p = X.shape
    def lg(w):
        prob = np.clip(expit(w[0] + X @ w[1:]), 1e-12, 1 - 1e-12)
        ll = -np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob))
        reg = 0.5 * (lam / n) * np.sum(w[1:] ** 2)
        diff = (prob - y) / n
        return ll + reg, np.concatenate([[np.sum(diff)], X.T @ diff + (lam / n) * w[1:]])
    return minimize(lg, np.zeros(p + 1), jac=True, method="L-BFGS-B").x


def fit_lasso(X, y, lam=0.04, n_iter=350):
    """FISTA proximal gradient for L1-penalized logistic regression."""
    n, p = X.shape
    L = 0.25 * (np.linalg.norm(X, ord=2) ** 2) / n + 1e-4
    step = 1.0 / L
    w = np.zeros(p + 1)
    z = w.copy()
    t = 1.0
    for _ in range(n_iter):
        prob = np.clip(expit(z[0] + X @ z[1:]), 1e-12, 1 - 1e-12)
        diff = (prob - y) / n
        g0 = np.sum(diff)
        g = X.T @ diff
        w_new = np.empty_like(w)
        w_new[0] = z[0] - step * g0
        v = z[1:] - step * g
        thr = step * lam
        w_new[1:] = np.sign(v) * np.maximum(np.abs(v) - thr, 0.0)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = w_new + ((t - 1.0) / t_new) * (w_new - w)
        w = w_new
        t = t_new
    return w


def fit_linear_svm(X, y, C=0.5):
    """L2-regularized squared-hinge linear SVM."""
    n, p = X.shape
    ym = np.where(y > 0.5, 1.0, -1.0)
    def lg(w):
        margins = 1.0 - ym * (w[0] + X @ w[1:])
        act = np.maximum(margins, 0.0)
        loss = 0.5 * np.sum(w[1:] ** 2) + C * np.sum(act ** 2)
        g0 = -2.0 * C * np.sum(act * ym)
        g = w[1:] - 2.0 * C * (X.T @ (act * ym))
        return loss, np.concatenate([[g0], g])
    return minimize(lg, np.zeros(p + 1), jac=True, method="L-BFGS-B").x


class SimpleDecisionTree:
    def __init__(self, max_depth=4, min_samples_leaf=5, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng
        self.tree = None

    def _fit_node(self, X, y, depth):
        p_pos = float(np.mean(y))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or p_pos in (0.0, 1.0):
            return ("leaf", p_pos)
        n, d = X.shape
        k = self.max_features or max(1, int(np.sqrt(d)))
        feats = self.rng.choice(d, size=min(k, d), replace=False)
        best_gini, best_f, best_t = 1e9, None, None
        for f in feats:
            vals = np.unique(X[:, f])
            if len(vals) <= 1:
                continue
            mids = 0.5 * (vals[:-1] + vals[1:])
            if len(mids) > 12:
                mids = np.quantile(X[:, f], np.linspace(0.1, 0.9, 9))
            for t in mids:
                left = X[:, f] <= t
                nl = int(left.sum())
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                pl = float(y[left].mean())
                pr = float(y[~left].mean())
                g = (nl * (1.0 - pl * pl - (1 - pl) ** 2) + nr * (1.0 - pr * pr - (1 - pr) ** 2)) / n
                if g < best_gini:
                    best_gini, best_f, best_t = g, f, float(t)
        if best_f is None:
            return ("leaf", p_pos)
        left = X[:, best_f] <= best_t
        return ("node", best_f, best_t,
                self._fit_node(X[left], y[left], depth + 1),
                self._fit_node(X[~left], y[~left], depth + 1))

    def fit(self, X, y):
        self.tree = self._fit_node(X, y, 0)
        return self

    def _pred_one(self, x, node):
        while node[0] != "leaf":
            _, f, t, l_ch, r_ch = node
            node = l_ch if x[f] <= t else r_ch
        return node[1]

    def predict_proba(self, X):
        return np.array([self._pred_one(row, self.tree) for row in X], dtype=float)


def fit_predict_rf(X_tr, y_tr, X_te, n_trees=60, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    preds = np.zeros(len(X_te), dtype=float)
    for _ in range(n_trees):
        idx = rng.integers(0, n, size=n)
        tree = SimpleDecisionTree(max_depth=4, min_samples_leaf=5, rng=rng).fit(X_tr[idx], y_tr[idx])
        preds += tree.predict_proba(X_te)
    return preds / n_trees


def nested_10x5_oof_benchmark(X, y, seed_base=100):
    """Run strict repeated-CV repeated 10x5-fold patient-level OOF CV for 4 models."""
    models = ["Ridge", "LASSO", "Support vector machine", "Random forest"]
    oof_accum = {m: np.zeros(len(y), dtype=float) for m in models}
    fold_records = []
    n_rep = 10

    for rep in range(n_rep):
        print(f"Benchmark seed {seed_base}: repeat {rep+1}/{n_rep}", flush=True)
        rng = np.random.default_rng(seed_base + rep * 17)
        pos_f = np.array_split(rng.permutation(np.where(y == 1)[0]), 5)
        neg_f = np.array_split(rng.permutation(np.where(y == 0)[0]), 5)
        for k in range(5):
            te = np.concatenate([pos_f[k], neg_f[k]])
            tr = np.setdiff1d(np.arange(len(y)), te)
            fold_records.extend([{"Repeat":rep+1,"Fold":k+1,"Row":int(i),"Seed_base":seed_base} for i in te])
            X_tr, X_te = impute_and_scale(X[tr], X[te])
            y_tr = y[tr].astype(float)

            # Inner 3-fold tuning for Ridge & LASSO
            best_lam_r, best_auc_r = 2.0, -1.0
            for lam in (0.5, 2.0, 8.0, 25.0):
                wr = fit_ridge(X_tr, y_tr, lam=lam)
                # Fast internal score via 3-fold split
                p_in = np.zeros(len(y_tr))
                p3 = np.array_split(np.where(y_tr == 1)[0], 3)
                n3 = np.array_split(np.where(y_tr == 0)[0], 3)
                for j in range(3):
                    iv = np.concatenate([p3[j], n3[j]])
                    it = np.setdiff1d(np.arange(len(y_tr)), iv)
                    wj = fit_ridge(X_tr[it], y_tr[it], lam=lam)
                    p_in[iv] = expit(wj[0] + X_tr[iv] @ wj[1:])
                auc_j, _, _ = delong_auc_ci(y_tr, p_in)
                if auc_j > best_auc_r:
                    best_auc_r, best_lam_r = auc_j, lam
            wr = fit_ridge(X_tr, y_tr, lam=best_lam_r)
            oof_accum["Ridge"][te] += expit(wr[0] + X_te @ wr[1:])

            best_lam_l, best_auc_l = 0.03, -1.0
            for lam in (0.01, 0.03, 0.07):
                p_in = np.zeros(len(y_tr))
                for j in range(3):
                    iv = np.concatenate([p3[j], n3[j]])
                    it = np.setdiff1d(np.arange(len(y_tr)), iv)
                    wj = fit_lasso(X_tr[it], y_tr[it], lam=lam, n_iter=200)
                    p_in[iv] = expit(wj[0] + X_tr[iv] @ wj[1:])
                auc_j, _, _ = delong_auc_ci(y_tr, p_in)
                if auc_j > best_auc_l:
                    best_auc_l, best_lam_l = auc_j, lam
            wl = fit_lasso(X_tr, y_tr, lam=best_lam_l, n_iter=300)
            oof_accum["LASSO"][te] += expit(wl[0] + X_te @ wl[1:])

            ws = fit_linear_svm(X_tr, y_tr, C=0.25)
            oof_accum["Support vector machine"][te] += expit(ws[0] + X_te @ ws[1:])

            oof_accum["Random forest"][te] += fit_predict_rf(X_tr, y_tr, X_te, n_trees=50, seed=seed_base + rep * 31 + k)

    for m in models:
        oof_accum[m] /= n_rep
    pd.DataFrame(fold_records).to_csv(DATA_DIR / f"private_supplementary_folds_{seed_base}.csv", index=False)
    return oof_accum


# =========================================================================
# eFigure 5: 5 Core Clinical Trait Changes Boxplots (A) + Single-Trait ROC (B)
# =========================================================================
def make_efigure5():
    df_d = pd.read_csv(RAW_DIR / "clean_delta_18traits.csv")
    traits = [
        ("Hb", "Hb", "ΔHb (g/dL)", C_CORAL, +1),
        ("MCV", "MCV", "ΔMCV (fL)", C_GOLD, +1),
        ("MCH", "MCH", "ΔMCH (pg)", C_BLUE, +1),
        ("WBC", "WBC", "ΔWBC (×10⁹/L)", "#8665A3", -1),
        ("RETIC", "Reticulocytes", "ΔReticulocytes (%)", "#7C8EA6", -1),
    ]
    fig, ax_b = plt.subplots(figsize=(3.35, 2.80))
    ax_b.plot([0, 1], [0, 1], color=C_MUTED, linestyle="--", linewidth=0.75, zorder=1)
    ax_b.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax_b.xaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax_b.set_axisbelow(True)

    roc_rows = []
    # Custom non-overlapping label offsets for Youden points
    offsets = {
        "Hb":            (-0.04, 0.09, "right"),
        "MCV":           (-0.05, 0.08, "right"),
        "MCH":           (-0.04, 0.11, "right"),
        "WBC":           (-0.05, 0.06, "right"),
        "Reticulocytes": (0.10, -0.04, "left"),
    }
    for col, label, _, color, sign in traits:
        sub = df_d[["Responder", col]].dropna()
        y_t = sub["Responder"].values.astype(int)
        s_raw = sub[col].values.astype(float)
        s_dir = sign * s_raw
        fpr, tpr, thr = roc_curve_np(y_t, s_dir)
        auc, lo, hi = delong_auc_ci(y_t, s_dir)
        j_idx = int(np.argmax(tpr - fpr))
        opt_thr = sign * thr[j_idx]
        roc_rows.append({"Trait": label, "AUC": round(auc, 3), "CI_Low": round(lo, 2),
                         "CI_High": round(hi, 2), "Youden_Threshold": round(opt_thr, 2)})

        ax_b.plot(fpr, tpr, color=color, linewidth=1.35, zorder=3,
                  label=f"Δ{label}: {auc:.3f} ({lo:.2f}–{hi:.2f})")
        ax_b.scatter([fpr[j_idx]], [tpr[j_idx]], s=24, color=color, edgecolors=C_INK, linewidth=0.6, zorder=5)
        dx, dy, ha = offsets[label]
        tx = np.clip(fpr[j_idx] + dx, 0.04, 0.94)
        ty = np.clip(tpr[j_idx] + dy, 0.06, 0.96)
        ax_b.annotate(
            f"{label}: {opt_thr:.2f}", xy=(fpr[j_idx], tpr[j_idx]), xytext=(tx, ty),
            ha=ha, va="center", fontsize=5.9, color=C_INK,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55), zorder=6,
        )

    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.03)
    ax_b.set_xlabel("1 − Specificity", fontsize=FS_LABEL)
    ax_b.set_ylabel("Sensitivity", fontsize=FS_LABEL)
    ax_b.tick_params(labelsize=FS_TICK)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID,
                framealpha=0.95, fontsize=6.2, handlelength=1.5)

    pd.DataFrame(roc_rows).to_csv(DATA_DIR / "eFigure5_single_trait_delta_ROC.csv", index=False)
    save_fig(fig, "eFigure5_Clinical_Changes_and_ROC")


def make_efigure6():
    df_pre = pd.read_csv(RAW_DIR / "clean_preHU_18traits.csv")
    df_pos = pd.read_csv(TBL_DIR / "clean_posHU_18traits.csv")
    traits = [
        ("Hb",    "Hb",            "Hb (g/dL)"),
        ("MCV",   "MCV",           "MCV (fL)"),
        ("MCH",   "MCH",           "MCH (pg)"),
        ("WBC",   "WBC",           r"WBC ($\times10^9$/L)"),
        ("RETIC", "Reticulocytes", "Reticulocytes (%)"),
    ]

    fig = plt.figure(figsize=(7.08, 6.25))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.95], hspace=0.34)
    gs_a = outer[0].subgridspec(2, 3, wspace=0.34, hspace=0.46)
    rng = np.random.default_rng(42)

    box_cols = [C_GOLD_SOFT, C_BLUE_SOFT, C_GOLD, C_BLUE]
    dot_cols = [C_GOLD, C_BLUE, "#A67721", "#245470"]

    for idx, (col, label, ylabel) in enumerate(traits):
        ax = fig.add_subplot(gs_a[idx // 3, idx % 3])
        pre0 = df_pre.loc[df_pre["Responder"] == 0, col].dropna().values
        pre1 = df_pre.loc[df_pre["Responder"] == 1, col].dropna().values
        pos0 = df_pos.loc[df_pos["Responder"] == 0, col].dropna().values
        pos1 = df_pos.loc[df_pos["Responder"] == 1, col].dropna().values

        _, p_pre = mannwhitneyu(pre0, pre1, alternative="two-sided")
        _, p_pos = mannwhitneyu(pos0, pos1, alternative="two-sided")

        ax.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
        ax.set_axisbelow(True)

        data4 = [pre0, pre1, pos0, pos1]
        pos4 = [0, 0.9, 2.2, 3.1]
        bp = ax.boxplot(
            data4, positions=pos4, widths=0.58, patch_artist=True, showfliers=False, zorder=3,
            boxprops=dict(linewidth=0.7, edgecolor=C_SLATE),
            whiskerprops=dict(linewidth=0.65, color=C_SLATE),
            capprops=dict(linewidth=0.65, color=C_SLATE),
            medianprops=dict(linewidth=1.05, color=C_INK),
        )
        for k in range(4):
            bp["boxes"][k].set_facecolor(box_cols[k])
            ax.scatter(pos4[k] + rng.uniform(-0.16, 0.16, len(data4[k])), data4[k],
                       s=6.5, color=dot_cols[k], alpha=0.68, edgecolors="white", lw=0.18, zorder=4)

        all_v = np.concatenate(data4)
        ymin, ymax = np.min(all_v), np.max(all_v)
        span = max(ymax - ymin, 1e-6)
        by = ymax + 0.08 * span
        bh = 0.04 * span
        # Pre-HU bracket
        ax.plot([0, 0, 0.9, 0.9], [by - bh, by, by, by - bh], color=C_SLATE, lw=0.62, zorder=5)
        ax.text(0.45, by + 0.02 * span, fmt_p(p_pre), ha="center", va="bottom", fontsize=5.3, color=C_INK)
        # Post-HU bracket
        ax.plot([2.2, 2.2, 3.1, 3.1], [by - bh, by, by, by - bh], color=C_SLATE, lw=0.62, zorder=5)
        ax.text(2.65, by + 0.02 * span, fmt_p(p_pos), ha="center", va="bottom", fontsize=5.3, color=C_INK)

        ax.set_ylim(ymin - 0.08 * span, by + 0.22 * span)
        ax.set_xlim(-0.55, 3.65)
        ax.set_xticks([0.45, 2.65])
        ax.set_xticklabels(["Pre-HU", "Post-HU"], fontsize=6.3)
        ax.tick_params(axis="y", labelsize=6.0)
        ax.set_ylabel(ylabel, fontsize=6.5)
        ax.set_title(label, fontsize=7.0, pad=3, color=C_INK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.text(-0.34, 1.08, "A", transform=ax.transAxes, fontsize=FS_PANEL, fontweight="normal", va="bottom", ha="left")

    # Legend in empty 6th slot
    ax_leg = fig.add_subplot(gs_a[1, 2])
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=C_GOLD_SOFT, edgecolor=C_SLATE, linewidth=0.7, label="Pre-HU Non-/Poor"),
        Patch(facecolor=C_BLUE_SOFT, edgecolor=C_SLATE, linewidth=0.7, label="Pre-HU Responder"),
        Patch(facecolor=C_GOLD, edgecolor=C_SLATE, linewidth=0.7, label="Post-HU Non-/Poor"),
        Patch(facecolor=C_BLUE, edgecolor=C_SLATE, linewidth=0.7, label="Post-HU Responder"),
    ]
    ax_leg.legend(handles=handles, loc="center", frameon=False, fontsize=6.6, handlelength=1.3)

    # Panel B: Pre-HU Hb ROC curve
    gs_b = outer[1].subgridspec(1, 3, width_ratios=[0.18, 1.0, 0.18])
    ax_b = fig.add_subplot(gs_b[0, 1])
    sub = df_pre[["Responder", "Hb"]].dropna()
    y_t = sub["Responder"].values.astype(int)
    s_hb = sub["Hb"].values.astype(float)
    fpr, tpr, thr = roc_curve_np(y_t, s_hb)
    auc, lo, hi = delong_auc_ci(y_t, s_hb)
    j_idx = int(np.argmax(tpr - fpr))
    opt_thr = thr[j_idx]

    ax_b.plot([0, 1], [0, 1], color=C_MUTED, linestyle="--", linewidth=0.75, zorder=1)
    ax_b.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax_b.xaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.plot(fpr, tpr, color=C_CORAL, linewidth=1.6, zorder=3,
              label=f"Pre-HU Hb: AUC = {auc:.3f} ({lo:.2f}–{hi:.2f})")
    ax_b.scatter([fpr[j_idx]], [tpr[j_idx]], s=30, color=C_CORAL, edgecolors=C_INK, linewidth=0.65, zorder=5)
    ax_b.annotate(
        f"Optimal cutoff: {opt_thr:.2f} g/dL",
        xy=(fpr[j_idx], tpr[j_idx]), xytext=(max(fpr[j_idx] - 0.12, 0.06), min(tpr[j_idx] + 0.14, 0.90)),
        ha="center", va="bottom", fontsize=6.3, color=C_INK,
        arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65), zorder=6,
    )
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.03)
    ax_b.set_xlabel("1 − Specificity", fontsize=FS_LABEL)
    ax_b.set_ylabel("Sensitivity", fontsize=FS_LABEL)
    ax_b.tick_params(labelsize=FS_TICK)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.95, fontsize=6.5)
    ax_b.text(-0.20, 1.02, "B", transform=ax_b.transAxes, fontsize=FS_PANEL, fontweight="normal", va="bottom", ha="left")

    pd.DataFrame([{"Trait": "Pre-HU Hb", "AUC": round(auc, 3), "CI_Low": round(lo, 2),
                   "CI_High": round(hi, 2), "Youden_Cutoff_g_dL": round(opt_thr, 2)}]).to_csv(
        DATA_DIR / "eFigure6_preHU_Hb_ROC.csv", index=False
    )
    save_fig(fig, "eFigure6_PrePost_Clinical_and_PreHU_Hb_ROC")


# =========================================================================
# eFigure 7: Five-fold 7-Variant Integrated PRS Evaluation (A + B)
# =========================================================================
def make_efigure7():
    make_prs_figure(plt, RAW_DIR, PRS_SCORES, 7, save_fig)


# =========================================================================
# eFigure 8 (5-Variant & 7-Variant Multi-Algorithm ROC) & eFigure 9 (Delta Clinical)
# =========================================================================
def plot_multi_algo_roc(ax, y, oof_dict, panel_letter=None):
    styles = [
        ("Ridge",                  C_BLUE,  "-"),
        ("LASSO",                  C_CORAL, "-"),
        ("Support vector machine", C_TEAL,  "-"),
        ("Random forest",          C_GOLD,  "-"),
    ]
    ax.plot([0, 1], [0, 1], color=C_MUTED, linestyle="--", linewidth=0.75, zorder=1)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax.xaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax.set_axisbelow(True)

    rows = []
    for name, color, ls in styles:
        s = oof_dict[name]
        fpr, tpr, _ = roc_curve_np(y, s)
        auc, lo, hi = delong_auc_ci(y, s)
        rows.append({"Model": name, "OOF_AUC": round(auc, 3), "CI_Low": round(lo, 2), "CI_High": round(hi, 2)})
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=1.45, zorder=3,
                label=f"{name}: {auc:.3f} ({lo:.2f}–{hi:.2f})")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("1 − Specificity", fontsize=FS_LABEL)
    ax.set_ylabel("Sensitivity", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID,
              framealpha=0.95, fontsize=6.1, handlelength=1.4)
    if panel_letter:
        ax.text(-0.18, 1.03, panel_letter, transform=ax.transAxes, fontsize=FS_PANEL, fontweight="normal", va="bottom", ha="left")
    return rows


def make_efigure8_and_9():
    lu = pd.read_csv(RAW_DIR / "all.raw", sep=r"\s+")
    be = pd.read_csv(RAW_DIR / "toal.raw", sep=r"\s+")
    geno = pd.concat([lu, be], ignore_index=True)
    geno["Responder"] = (geno["PHENOTYPE"] == 2).astype(int)

    df_d = pd.read_csv(RAW_DIR / "clean_delta_18traits.csv")
    merged = pd.merge(df_d, geno, on="IID", suffixes=("", "_g"))
    y = merged["Responder"].values.astype(int)

    snps5 = ["rs921067336_T", "rs10209114_T", "rs13109747_T", "rs10017772_C", "rs11754021_G"]
    snps7 = snps5 + ["rs34198557_T", "rs16966563_C"]
    clin5 = ["Hb", "MCV", "MCH", "WBC", "RETIC"]

    oof_5 = nested_10x5_oof_benchmark(merged[snps5].values.astype(float), y, seed_base=101)
    oof_7 = nested_10x5_oof_benchmark(merged[snps7].values.astype(float), y, seed_base=202)
    oof_c = nested_10x5_oof_benchmark(merged[clin5].values.astype(float), y, seed_base=303)

    private_predictions = pd.DataFrame({"IID":merged.IID,"Responder":y})
    for tag,predictions in [("5_variant",oof_5),("7_variant",oof_7),("clinical",oof_c)]:
        for model,values in predictions.items(): private_predictions[tag+"_"+model]=values
    private_predictions.to_csv(DATA_DIR / "private_supplementary_oof_predictions.csv",index=False,float_format="%.17g")
    # eFigure 8: Side-by-side 5-variant (A) & 7-variant (B) multi-algorithm ROC
    fig8, axes8 = plt.subplots(1, 2, figsize=(7.08, 3.25))
    plt.subplots_adjust(wspace=0.28)
    r5 = plot_multi_algo_roc(axes8[0], y, oof_5, panel_letter="A")
    axes8[0].set_title("5-variant direct panel", fontsize=7.6, pad=5, color=C_INK)
    r7 = plot_multi_algo_roc(axes8[1], y, oof_7, panel_letter="B")
    axes8[1].set_title("7-variant integrated panel", fontsize=7.6, pad=5, color=C_INK)
    save_fig(fig8, "eFigure8_Genetic_Models_ROC")

    # eFigure 9: 5 core HbF-related clinical trait changes multi-algorithm ROC
    fig9, ax9 = plt.subplots(figsize=(3.75, 3.35))
    rc = plot_multi_algo_roc(ax9, y, oof_c, panel_letter=None)
    save_fig(fig9, "eFigure9_Clinical_Models_ROC")

    all_bench = []
    for tag, rows in [("5_variant_direct", r5), ("7_variant_integrated", r7), ("Delta_5_clinical", rc)]:
        for row in rows:
            all_bench.append({"Feature_Set": tag, **row})
    pd.DataFrame(all_bench).to_csv(DATA_DIR / "eFigure8_9_nestedCV_4algo_benchmark.csv", index=False)
    print(pd.DataFrame(all_bench).to_string(index=False))


def main():
    global RAW_DIR, TBL_DIR, FIG_DIR, DATA_DIR, PRS_SCORES
    p=parser(__doc__)
    p.add_argument('--figures',nargs='+',type=int,choices=range(5,10),default=list(range(5,10)))
    p.add_argument('--prs-scores',type=Path)
    p.add_argument('--refit-benchmarks',action='store_true',
                   help='Refit models for a new benchmark; export fold membership and patient-level predictions to the controlled results folder')
    args=configure(p.parse_args())
    RAW_DIR=args.data_dir;TBL_DIR=args.results_dir;DATA_DIR=TBL_DIR;FIG_DIR=args.figures_dir
    PRS_SCORES=(args.prs_scores or TBL_DIR/'clean_oof_prs_scores.csv').resolve()
    for n in [v for v in args.figures if v <= 7]:
        globals()[f'make_efigure{n}']()
    if any(n in args.figures for n in [8,9]):
        if args.refit_benchmarks:
            make_efigure8_and_9()
        else:
            from generate_published_supp_roc import generate
            generate(plt,save_fig)


if __name__ == '__main__':
    main()
