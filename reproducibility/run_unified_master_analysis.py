#!/usr/bin/env python3
"""
Unified Master Reproducibility Script — Angolan Pediatric SCA Hydroxyurea Pharmacogenomics (JGG).

One-click execution:
    python3 run_unified_master_analysis.py

Reproduces 100% of eTable 2 (site-stratified GEMMA) and eTable 10 (7-variant candidate panel,
26-variant nonredundant candidate pool in-fold selection, and full 1,270-variant in-fold sensitivity analysis)
using standard scipy.stats.ttest_ind(equal_var=False) and L2-penalized Ridge logistic regression.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind, norm
from scipy.optimize import minimize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")



def delong_auc_and_var(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    m, n = len(pos), len(neg)
    comp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    V10, V01 = comp.mean(axis=1), comp.mean(axis=0)
    auc = float(V10.mean())
    var = (float(np.var(V10, ddof=1)) / m if m > 1 else 0.0) + (float(np.var(V01, ddof=1)) / n if n > 1 else 0.0)
    return auc, var, V10, V01


def delong_ci(y_true, y_score, alpha=0.05):
    auc, var, _, _ = delong_auc_and_var(y_true, y_score)
    z = norm.ppf(1.0 - alpha / 2.0)
    se = np.sqrt(max(var, 0.0))
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se)


def paired_delong_test(y_true, score_a, score_b):
    auc_a, _, V10_a, V01_a = delong_auc_and_var(y_true, score_a)
    auc_b, _, V10_b, V01_b = delong_auc_and_var(y_true, score_b)
    m, n = len(V10_a), len(V01_a)
    d10, d01 = V10_b - V10_a, V01_b - V01_a
    var_diff = (np.var(d10, ddof=1) / m if m > 1 else 0.0) + (np.var(d01, ddof=1) / n if n > 1 else 0.0)
    diff = auc_b - auc_a
    if var_diff <= 1e-15:
        return diff, 1.0
    return diff, float(2.0 * norm.sf(abs(diff / np.sqrt(var_diff))))


def brier_and_calibration(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((y_true - p) ** 2))
    logit_p = np.log(p / (1.0 - p))
    res = minimize(lambda ab: np.mean(np.logaddexp(0, np.clip(ab[0] + ab[1] * logit_p, -30, 30)) - y_true * np.clip(ab[0] + ab[1] * logit_p, -30, 30)), [0.0, 1.0], method="BFGS")
    return brier, float(res.x[0]), float(res.x[1])


def fit_l2_logistic(X, y, lam=2.0):
    n, p = X.shape
    Xb = np.column_stack([np.ones(n), X])
    def obj(w):
        z = np.clip(Xb @ w, -30, 30)
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * (lam / n) * np.sum(w[1:] ** 2)
        p_hat = 1.0 / (1.0 + np.exp(-z))
        grad = (Xb.T @ (p_hat - y)) / n
        grad[1:] += (lam / n) * w[1:]
        return loss, grad
    return minimize(obj, np.zeros(p + 1), jac=True, method="L-BFGS-B").x


def predict_prob(X, w):
    z = np.clip(w[0] + X @ w[1:], -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def prep_scale(X_tr, X_te):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr = np.where(np.isnan(X_tr), med, X_tr)
    Xte = np.where(np.isnan(X_te), med, X_te)
    mu = Xtr.mean(axis=0)
    sd = np.where(Xtr.std(axis=0) < 1e-8, 1.0, Xtr.std(axis=0))
    return (Xtr - mu) / sd, (Xte - mu) / sd


def screen_snps_welch(G_tr, y_tr):
    m = np.nanmean(G_tr, axis=0)
    G_imp = np.where(np.isnan(G_tr), m, G_tr)
    res = ttest_ind(G_imp[y_tr == 1], G_imp[y_tr == 0], axis=0, equal_var=False)
    return np.where(np.isnan(res.pvalue), 1.0, res.pvalue)


def screen_clin_spearman(C_tr, dhbf_tr):
    pvals = np.ones(C_tr.shape[1])
    for j in range(C_tr.shape[1]):
        mask = ~np.isnan(C_tr[:, j]) & ~np.isnan(dhbf_tr)
        if mask.sum() >= 10:
            _, p = spearmanr(C_tr[mask, j], dhbf_tr[mask])
            pvals[j] = p if not np.isnan(p) else 1.0
    return pvals


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.clip(np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1], 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def build_etable1():
    lu = pd.read_csv(os.path.join(DATA_DIR, "luanda_pc15.assoc.txt"), sep="\t")
    be0 = pd.read_csv(os.path.join(DATA_DIR, "bengo_pc0.assoc.txt"), sep="\t")
    lu["fdr_lrt"] = bh_fdr(lu["p_lrt"].values)
    be0["fdr_lrt"] = bh_fdr(be0["p_lrt"].values)
    lu_idx, be0_idx = lu.set_index("rs"), be0.set_index("rs")

    key_variants = [
        ("rs921067336", "BCL11A", 2), ("rs10209114", "ETAA1", 2),
        ("rs13109747", "DCHS2", 4), ("rs12500437", "DCHS2", 4),
        ("rs10017772", "DCHS2", 4), ("rs11754021", "HBS1L", 6),
        ("rs16966563", "NOS2", 17), ("rs34198557", "EML1", 14),
        ("rs34291820", "NPRL3/HBZ region", 16), ("rs2541610", "NPRL3/HBZ region", 16),
    ]
    rows = []
    for rs, gene, chrom in key_variants:
        rl, rb0 = lu_idx.loc[rs], be0_idx.loc[rs]
        same_a1 = (rl["allele1"] == rb0["allele1"])
        b_be = float(rb0["beta"]) if same_a1 else -float(rb0["beta"])
        af_be = float(rb0["af"]) if same_a1 else (1.0 - float(rb0["af"]))
        rows.append({
            "Chr": chrom, "Gene": gene, "SNP": rs,
            "Effect_Other_Allele": f"{rl['allele1']}/{rl['allele0']}",
            "Luanda_AF": round(float(rl["af"]), 3),
            "Luanda_GEMMA_Beta": round(float(rl["beta"]), 4),
            "Luanda_GEMMA_SE": round(float(rl["se"]), 4),
            "Luanda_GEMMA_P_LRT": float(rl["p_lrt"]),
            "Luanda_GEMMA_P_Wald": float(rl["p_wald"]),
            "Luanda_GEMMA_FDR": round(float(rl["fdr_lrt"]), 4),
            "Bengo_AF": round(af_be, 3),
            "Bengo_GEMMA_pc0_Beta": round(b_be, 4),
            "Bengo_GEMMA_pc0_SE": round(float(rb0["se"]), 4),
            "Bengo_GEMMA_pc0_P_LRT": float(rb0["p_lrt"]),
            "Bengo_GEMMA_pc0_P_Wald": float(rb0["p_wald"]),
            "Bengo_GEMMA_pc0_FDR": round(float(rb0["fdr_lrt"]), 4),
            "Direction_Concordance": "Concordant" if (rl["beta"] * b_be > 0) else "Discordant",
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "etable2_gemma_site_comparison.csv"), index=False)
    return df


def run_models():
    geno_full = pd.read_csv(os.path.join(DATA_DIR, "full_panel_125x_genotypes.csv"))
    iids = geno_full["IID"].values
    site = (geno_full["Site"] == "Bengo").astype(int).values
    y = geno_full["Responder"].values.astype(int)
    snp_cols = [c for c in geno_full.columns if c not in ("IID", "Site", "Responder")]
    G_full = geno_full[snp_cols].values.astype(float)

    lu_raw = pd.read_csv(os.path.join(DATA_DIR, "all.raw"), sep=r"\s+")
    be_raw = pd.read_csv(os.path.join(DATA_DIR, "toal.raw"), sep=r"\s+")
    comb_raw = pd.concat([lu_raw, be_raw], ignore_index=True).set_index("IID").loc[iids]
    meta_cols = {"FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE"}
    pool_cols = [c for c in comb_raw.columns if c not in meta_cols and not c.startswith("rs12500437_")]
    G_pool = comb_raw[pool_cols].values.astype(float)

    fixed7_rs = ["rs921067336", "rs10209114", "rs13109747", "rs10017772", "rs11754021", "rs16966563", "rs34198557"]
    fixed7_idx = [snp_cols.index(s) for s in fixed7_rs]
    G_fixed7 = G_full[:, fixed7_idx]

    demo = pd.read_csv(os.path.join(DATA_DIR, "clean_demographics.csv")).set_index("IID").loc[iids]
    pre18 = pd.read_csv(os.path.join(DATA_DIR, "clean_preHU_18traits.csv")).set_index("IID").loc[iids]
    delta18 = pd.read_csv(os.path.join(DATA_DIR, "clean_delta_18traits.csv")).set_index("IID").loc[iids]

    X_base = np.column_stack([
        pre18["HbF"].values.astype(float),
        demo["Male"].values.astype(float),
        demo["Age1stManifestation_months"].values.astype(float),
    ])
    d_hbf = delta18["HbF"].values.astype(float)
    clin17_cols = [c for c in delta18.columns if c not in ("Cohort", "Responder", "HbF")]
    X_clin17 = delta18[clin17_cols].values.astype(float)
    X_clin5 = delta18[["Hb", "MCV", "MCH", "WBC", "RETIC"]].values.astype(float)

    rng = np.random.default_rng(42)
    n = len(y)
    keys = [
        "base", "fixed7_gen", "base_plus_fixed7", "fixed5_dclin", "fixed7_plus_dclin5",
        "pool27_gen", "base_plus_pool27", "infold_dclin", "pool27_plus_dclin",
        "full1270_gen", "base_plus_full1270", "full1270_plus_dclin"
    ]
    oof = {k: np.zeros(n) for k in keys}

    for rep in range(10):
        print(f'Primary model cross-validation: repeat {rep + 1}/10', flush=True)
        idx1 = np.where(y == 1)[0]; rng.shuffle(idx1)
        idx0 = np.where(y == 0)[0]; rng.shuffle(idx0)
        f1, f0 = np.array_split(idx1, 5), np.array_split(idx0, 5)
        tmp = {k: np.zeros(n) for k in keys}
        for k in range(5):
            te = np.concatenate([f1[k], f0[k]])
            tr = np.setdiff1d(np.arange(n), te)

            Btr, Bte = prep_scale(X_base[tr], X_base[te])
            G7tr, G7te = prep_scale(G_fixed7[tr], G_fixed7[te])
            C5tr, C5te = prep_scale(X_clin5[tr], X_clin5[te])

            tmp["base"][te] = predict_prob(Bte, fit_l2_logistic(Btr, y[tr], lam=2.0))
            tmp["fixed7_gen"][te] = predict_prob(G7te, fit_l2_logistic(G7tr, y[tr], lam=2.0))
            tmp["base_plus_fixed7"][te] = predict_prob(np.hstack([Bte, G7te]), fit_l2_logistic(np.hstack([Btr, G7tr]), y[tr], lam=2.0))
            tmp["fixed5_dclin"][te] = predict_prob(C5te, fit_l2_logistic(C5tr, y[tr], lam=2.0))
            tmp["fixed7_plus_dclin5"][te] = predict_prob(np.hstack([G7te, C5te]), fit_l2_logistic(np.hstack([G7tr, C5tr]), y[tr], lam=2.0))

            # In-fold Δ clinical screening (all 17 non-HbF traits, Spearman P < 0.05)
            pc = screen_clin_spearman(X_clin17[tr], d_hbf[tr])
            c_idx = np.where(pc < 0.05)[0]
            if len(c_idx) < 2: c_idx = np.argsort(pc)[:5]
            Ctr, Cte = prep_scale(X_clin17[tr][:, c_idx], X_clin17[te][:, c_idx])
            tmp["infold_dclin"][te] = predict_prob(Cte, fit_l2_logistic(Ctr, y[tr], lam=2.0))

            # 26-SNP nonredundant candidate pool in-fold screening (Welch P < 0.05)
            p27 = screen_snps_welch(G_pool[tr], y[tr])
            s27 = np.where(p27 < 0.05)[0]
            if len(s27) < 3: s27 = np.argsort(p27)[:5]
            G27tr, G27te = prep_scale(G_pool[tr][:, s27], G_pool[te][:, s27])
            tmp["pool27_gen"][te] = predict_prob(G27te, fit_l2_logistic(G27tr, y[tr], lam=2.0))
            tmp["base_plus_pool27"][te] = predict_prob(np.hstack([Bte, G27te]), fit_l2_logistic(np.hstack([Btr, G27tr]), y[tr], lam=2.0))
            tmp["pool27_plus_dclin"][te] = predict_prob(np.hstack([G27te, Cte]), fit_l2_logistic(np.hstack([G27tr, Ctr]), y[tr], lam=2.0))

            # Full 1,270-variant panel sensitivity (Welch P < 0.01)
            pf = screen_snps_welch(G_full[tr], y[tr])
            sf = np.where(pf < 0.01)[0]
            if len(sf) < 3: sf = np.argsort(pf)[:5]
            Gftr, Gfte = prep_scale(G_full[tr][:, sf], G_full[te][:, sf])
            tmp["full1270_gen"][te] = predict_prob(Gfte, fit_l2_logistic(Gftr, y[tr], lam=10.0))
            tmp["base_plus_full1270"][te] = predict_prob(np.hstack([Bte, Gfte]), fit_l2_logistic(np.hstack([Btr, Gftr]), y[tr], lam=10.0))
            tmp["full1270_plus_dclin"][te] = predict_prob(np.hstack([Gfte, Cte]), fit_l2_logistic(np.hstack([Gftr, Ctr]), y[tr], lam=10.0))

        for key in keys:
            oof[key] += tmp[key] / 10.0

    oof_df = pd.DataFrame({"IID": iids, "Site": geno_full["Site"], "Responder": y})
    for k, v in oof.items():
        oof_df[f"prob_{k}"] = np.round(v, 6)
    oof_df.to_csv(os.path.join(RES_DIR, "oof_predictions_all_models.csv"), index=False)

    # Luanda (n=98) -> Bengo (n=27) site split
    tr, te = np.where(site == 0)[0], np.where(site == 1)[0]
    Btr, Bte = prep_scale(X_base[tr], X_base[te])
    G7tr, G7te = prep_scale(G_fixed7[tr], G_fixed7[te])
    C5tr, C5te = prep_scale(X_clin5[tr], X_clin5[te])

    pc_lu = screen_clin_spearman(X_clin17[tr], d_hbf[tr])
    c_lu = np.where(pc_lu < 0.05)[0]
    Ctr_lu, Cte_lu = prep_scale(X_clin17[tr][:, c_lu], X_clin17[te][:, c_lu])

    p27_lu = screen_snps_welch(G_pool[tr], y[tr])
    s27_lu = np.where(p27_lu < 0.05)[0]
    G27tr, G27te = prep_scale(G_pool[tr][:, s27_lu], G_pool[te][:, s27_lu])

    lu_gemma = pd.read_csv(os.path.join(DATA_DIR, "luanda_pc15.assoc.txt"), sep="\t").set_index("rs")
    lu_sig_idx = [snp_cols.index(s) for s in lu_gemma[lu_gemma["p_lrt"] < 0.01].index if s in snp_cols]
    Gftr, Gfte = prep_scale(G_full[tr][:, lu_sig_idx], G_full[te][:, lu_sig_idx])

    bp = {
        "base": predict_prob(Bte, fit_l2_logistic(Btr, y[tr], lam=2.0)),
        "fixed7_gen": predict_prob(G7te, fit_l2_logistic(G7tr, y[tr], lam=2.0)),
        "base_plus_fixed7": predict_prob(np.hstack([Bte, G7te]), fit_l2_logistic(np.hstack([Btr, G7tr]), y[tr], lam=2.0)),
        "fixed5_dclin": predict_prob(C5te, fit_l2_logistic(C5tr, y[tr], lam=2.0)),
        "fixed7_plus_dclin5": predict_prob(np.hstack([G7te, C5te]), fit_l2_logistic(np.hstack([G7tr, C5tr]), y[tr], lam=2.0)),
        "infold_dclin": predict_prob(Cte_lu, fit_l2_logistic(Ctr_lu, y[tr], lam=2.0)),
        "pool27_plus_dclin": predict_prob(np.hstack([G27te, Cte_lu]), fit_l2_logistic(np.hstack([G27tr, Ctr_lu]), y[tr], lam=2.0)),
        "full1270_gen": predict_prob(Gfte, fit_l2_logistic(Gftr, y[tr], lam=10.0)),
        "base_plus_full1270": predict_prob(np.hstack([Bte, Gfte]), fit_l2_logistic(np.hstack([Btr, Gftr]), y[tr], lam=10.0)),
        "full1270_plus_dclin": predict_prob(np.hstack([Gfte, Cte_lu]), fit_l2_logistic(np.hstack([Gftr, Ctr_lu]), y[tr], lam=10.0)),
    }
    bdf = pd.DataFrame({"IID": iids[te], "Responder": y[te]})
    for k, v in bp.items():
        bdf[f"prob_{k}"] = np.round(v, 6)
    bdf.to_csv(os.path.join(RES_DIR, "bengo_site_split_predictions.csv"), index=False)

    def row(fw, name, ye, sc, ref=None, rlbl=""):
        auc, lo, hi = delong_ci(ye, sc)
        brier, ci, cs = brier_and_calibration(ye, sc)
        if ref is not None:
            da, pv = paired_delong_test(ye, ref, sc)
            ds, ps_str = f"{da:+.3f}", (f"{pv:.4f}" if pv >= 0.0001 else "<0.0001")
        else:
            ds, ps_str = "—", "—"
        return {
            "Validation_Framework": fw, "Model": name,
            "AUC": round(auc, 3), "AUC_95CI": f"{lo:.2f}–{hi:.2f}",
            "Delta_AUC_vs_Ref": ds, "DeLong_P": ps_str, "Reference": rlbl if rlbl else "—",
            "Brier_Score": round(brier, 3), "Cal_Intercept": round(ci, 2), "Cal_Slope": round(cs, 2),
        }

    rows = [
        # 1. 7-variant candidate panel
        row("Repeated 10×5-fold CV (N = 125)", "Baseline (Pre-HU HbF + sex + age at first manifestation)", y, oof["base"]),
        row("Repeated 10×5-fold CV (N = 125)", "7-variant candidate panel", y, oof["fixed7_gen"]),
        row("Repeated 10×5-fold CV (N = 125)", "Baseline + 7-variant panel", y, oof["base_plus_fixed7"], oof["base"], "Baseline"),
        row("Repeated 10×5-fold CV (N = 125)", "Δ Clinical (5 core traits)", y, oof["fixed5_dclin"]),
        row("Repeated 10×5-fold CV (N = 125)", "7-variant + Δ Clinical (5 traits)", y, oof["fixed7_plus_dclin5"], oof["fixed5_dclin"], "Δ Clinical"),
        # 2. 26-variant nonredundant candidate pool in-fold selection
        row("Repeated 10×5-fold CV (26-SNP pool in-fold)", "In-fold Genetic (from 26-SNP pool)", y, oof["pool27_gen"]),
        row("Repeated 10×5-fold CV (26-SNP pool in-fold)", "Baseline + in-fold Genetic", y, oof["base_plus_pool27"], oof["base"], "Baseline"),
        row("Repeated 10×5-fold CV (26-SNP pool in-fold)", "In-fold Δ Clinical (17 traits)", y, oof["infold_dclin"]),
        row("Repeated 10×5-fold CV (26-SNP pool in-fold)", "In-fold Genetic + Δ Clinical", y, oof["pool27_plus_dclin"], oof["infold_dclin"], "In-fold Δ Clinical"),
        # 3. Full 1,270-variant panel in-fold sensitivity
        row("Sensitivity: 10×5-fold CV (1,270 SNPs in-fold)", "In-fold Genetic (from 1,270 SNPs)", y, oof["full1270_gen"]),
        row("Sensitivity: 10×5-fold CV (1,270 SNPs in-fold)", "Baseline + in-fold Genetic (1,270 SNPs)", y, oof["base_plus_full1270"], oof["base"], "Baseline"),
        row("Sensitivity: 10×5-fold CV (1,270 SNPs in-fold)", "In-fold Genetic (1,270 SNPs) + Δ Clinical", y, oof["full1270_plus_dclin"], oof["infold_dclin"], "In-fold Δ Clinical"),
        # 4. Luanda -> Bengo site split
        row("Luanda → Bengo site split (n = 27)", "Baseline (Pre-HU HbF + sex + age at first manifestation)", y[te], bp["base"]),
        row("Luanda → Bengo site split (n = 27)", "7-variant candidate panel", y[te], bp["fixed7_gen"]),
        row("Luanda → Bengo site split (n = 27)", "Baseline + 7-variant panel", y[te], bp["base_plus_fixed7"], bp["base"], "Baseline"),
        row("Luanda → Bengo site split (n = 27)", "Δ Clinical (5 core traits)", y[te], bp["fixed5_dclin"]),
        row("Luanda → Bengo site split (n = 27)", "7-variant + Δ Clinical (5 traits)", y[te], bp["fixed7_plus_dclin5"], bp["fixed5_dclin"], "Δ Clinical"),
        row("Luanda → Bengo site split (26-SNP pool)", "Luanda-screened Genetic + Δ Clinical", y[te], bp["pool27_plus_dclin"], bp["infold_dclin"], "Luanda Δ Clinical"),
        row("Sensitivity: Luanda → Bengo (1,270 SNPs)", "Luanda GEMMA Genetic (16 SNPs, P_LRT < 0.01)", y[te], bp["full1270_gen"]),
        row("Sensitivity: Luanda → Bengo (1,270 SNPs)", "Baseline + Luanda GEMMA Genetic", y[te], bp["base_plus_full1270"], bp["base"], "Baseline"),
        row("Sensitivity: Luanda → Bengo (1,270 SNPs)", "Luanda GEMMA Genetic + Δ Clinical", y[te], bp["full1270_plus_dclin"], bp["infold_dclin"], "Luanda Δ Clinical"),
    ]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(RES_DIR, "etable10_model_benchmarks.csv"), index=False)
    return res_df


def main():
    global DATA_DIR, RES_DIR
    from repro_config import parser, configure, require_files
    args = configure(parser(__doc__).parse_args())
    DATA_DIR, RES_DIR = str(args.data_dir), str(args.results_dir)
    require_files(args.data_dir, ['full_panel_125x_genotypes.csv', 'all.raw', 'toal.raw',
                                 'clean_demographics.csv', 'clean_preHU_18traits.csv',
                                 'clean_delta_18traits.csv', 'luanda_pc15.assoc.txt', 'bengo_pc0.assoc.txt'])
    et1 = build_etable1()
    et7 = run_models()
    print(f"eTable 2 ({len(et1)} variants) and eTable 10 ({len(et7)} rows) generated successfully.")
    print(et7[["Validation_Framework", "Model", "AUC", "Delta_AUC_vs_Ref", "DeLong_P"]].to_string(index=False))


if __name__ == "__main__":
    main()
