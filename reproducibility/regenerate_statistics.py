#!/usr/bin/env python3
"""Regenerate eTables 6 and 8 from the controlled-access matrices, without early rounding."""
import json
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr, chi2_contingency
from repro_config import parser, configure, require_files

TRAITS = [
    'Pain crises', 'Transfusions', 'Hospitalizations', 'Hb', 'RBC', 'MCV',
    'MCH', 'WBC', 'NEUT', 'PLT', 'RETIC', 'CREAT', 'LDH', 'Total urea',
    'BILT', 'AST', 'ALT',
]
DISPLAY = {
    'NEUT': 'Neutrophils',
    'RETIC': 'Reticulocytes',
    'CREAT': 'Creatinine',
    'Total urea': 'Urea',
    'BILT': 'Total bilirubin',
}

# Verified 21 unique loci / 23 variant-trait pairs (Hb=4, MCV=5, MCH=2, WBC=5, Reticulocytes=7)
TRAIT_LOCI = [
    ('rs16966563', 'WBC'),
    ('rs34198557', 'WBC'),
    ('rs1883354', 'MCV'),
    ('rs57723665', 'Reticulocytes'),
    ('rs1137933', 'Reticulocytes'),
    ('rs56251726', 'Hb'),
    ('rs10189857', 'Reticulocytes'),
    ('rs6545817', 'Reticulocytes'),
    ('rs2515641', 'Reticulocytes'),
    ('rs35182373', 'WBC'),
    ('rs61738760', 'MCV;MCH;Reticulocytes'),
    ('rs59962676', 'Hb'),
    ('rs4617548', 'WBC'),
    ('rs9494166', 'WBC'),
    ('rs168562', 'MCV'),
    ('rs1320571', 'Hb'),
    ('rs1564897830', 'MCH'),
    ('rs56216150', 'MCV'),
    ('rs11371', 'Hb'),
    ('rs6569990', 'Reticulocytes'),
    ('rs142959370', 'MCV'),
]


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('BH adjustment requires a finite vector of valid P values')
    order = np.argsort(p, kind='stable')
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1)
    return out


def display_p(v):
    return '<0.001' if v < 0.001 else f'{v:.3f}'


def regenerate(data_dir, results_dir):
    require_files(data_dir, ['clean_delta_18traits.csv', 'all.raw', 'toal.raw'])
    delta = pd.read_csv(data_dir / 'clean_delta_18traits.csv')
    if delta['IID'].duplicated().any():
        raise ValueError('Duplicate participant identifier in the clinical matrix')
    rows = []
    for trait in TRAITS:
        valid = delta[['HbF', trait]].dropna()
        rho, p = spearmanr(valid['HbF'].to_numpy(), valid[trait].to_numpy())
        rows.append({
            'Clinical_Trait': DISPLAY.get(trait, trait),
            'N': len(valid),
            'Spearman_rho': float(rho),
            'P': float(p),
        })
    t4 = pd.DataFrame(rows)
    t4['FDR'] = bh_adjust(t4['P'])

    geno = pd.concat(
        [pd.read_csv(data_dir / n, sep=r'\s+') for n in ['all.raw', 'toal.raw']],
        ignore_index=True,
    )
    if geno['IID'].duplicated().any() or not set(geno.PHENOTYPE).issubset({1, 2}):
        raise ValueError('Invalid or duplicated genotype participant records')
    y = (geno.PHENOTYPE == 2).astype(int).to_numpy()
    rows = []
    for rs, traits in TRAIT_LOCI:
        cols = [c for c in geno if c.startswith(rs + '_')]
        if len(cols) != 1:
            raise ValueError(f'Expected one dosage column for {rs}, found {cols}')
        dosage = geno[cols[0]].to_numpy()
        valid = np.isfinite(dosage)
        counts = pd.crosstab(dosage[valid], y[valid]).to_numpy()
        chi, p, df, _ = chi2_contingency(counts, correction=False)
        rows.append({
            'Variant': rs,
            'Associated_Traits': traits,
            'N': int(valid.sum()),
            'Chi_square': float(chi),
            'df': int(df),
            'P': float(p),
        })
    t5 = pd.DataFrame(rows)
    t5['FDR'] = bh_adjust(t5['P'])

    for number, table in [(6, t4), (8, t5)]:
        table.to_csv(
            results_dir / f'etable{number}_full_precision.csv',
            index=False,
            float_format='%.17g',
        )
        shown = table.copy()
        if number == 6:
            shown['Spearman_rho'] = table.Spearman_rho.map(lambda x: f'{x:.3f}')
        else:
            shown['Chi_square'] = table.Chi_square.map(lambda x: f'{x:.2f}')
            shown['Associated_Traits'] = table.Associated_Traits.str.replace(';', '; ', regex=False)
        for col in ['P', 'FDR']:
            shown[col] = table[col].map(display_p)
        if number == 8:
            shown['P'] = table.P.map(lambda x: '<0.001' if x < 0.001 else f'{x:.4f}')
        shown.to_csv(results_dir / f'etable{number}_display.csv', index=False)

    manifest = {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scipy': scipy.__version__,
        'clinical_test': 'Spearman, average ranks, pairwise complete observations',
        'clinical_BH_family': 17,
        'genotype_test': 'Pearson chi-square, correction=False',
        'genotype_BH_family': 21,
        'rounding': 'Display stage only; input values retained',
    }
    (results_dir / 'statistics_method.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8'
    )
    return t4, t5


def main():
    args = configure(parser(__doc__).parse_args())
    t4, t5 = regenerate(args.data_dir, args.results_dir)
    print(f'Regenerated eTable 6 ({len(t4)} traits) and eTable 8 ({len(t5)} variants).')


if __name__ == '__main__':
    main()
