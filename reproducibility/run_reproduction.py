#!/usr/bin/env python3
"""Reproduce tables, primary models and source figure panels (Fig 2-4, eFig 1-9) from an arbitrary directory."""
from pathlib import Path
import subprocess
import sys
from repro_config import parser, configure


def main():
    p = parser(__doc__)
    p.add_argument(
        '--refit-supplementary-benchmarks',
        action='store_true',
        help='Refit supplementary classifiers; retained for command compatibility (the default pipeline also refits them)',
    )
    args = configure(p.parse_args())
    here = Path(__file__).resolve().parent
    common = [
        '--data-dir', str(args.data_dir),
        '--results-dir', str(args.results_dir),
        '--figures-dir', str(args.figures_dir),
    ]
    stages = [
        ('regenerate_statistics.py', []),
        ('generate_genotype_table.py', []),
        ('generate_supplementary_sources.py', []),
        ('run_unified_master_analysis.py', []),
        ('prepare_plot_inputs.py', []),
        ('generate_fig2_panels.py', []),
        ('generate_fig3_panels.py', []),
        ('generate_efig1_to_4.py', []),
        ('generate_efig5_to_9.py', ['--refit-benchmarks']),
        ('generate_fig4_panels.py', []),
        ('generate_fig4c_shap.py', []),
        ('prepare_illustrator_panels.py', []),
        ('finalize_presentation.py', []),
    ]
    for name, extra in stages:
        print('Running ' + name, flush=True)
        subprocess.run([sys.executable, str(here / name), *common, *extra], check=True)
    print('Completed tables, primary-model refitting and all source figure panels (Fig 2-4, eFig 1-9).', flush=True)


if __name__ == '__main__':
    main()
