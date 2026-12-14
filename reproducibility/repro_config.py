"""Portable input and output paths for the manuscript reproduction scripts."""
from pathlib import Path
import argparse
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

HERE = Path(__file__).resolve().parent


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--data-dir', type=Path, default=HERE / 'data')
    p.add_argument('--results-dir', type=Path, default=HERE / 'results')
    p.add_argument('--figures-dir', type=Path, default=HERE / 'figures')
    return p


def configure(args):
    args.data_dir = args.data_dir.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    args.figures_dir = args.figures_dir.expanduser().resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    return args


def require_files(folder, names):
    missing = [str(Path(folder) / n) for n in names if not (Path(folder) / n).is_file()]
    if missing:
        raise FileNotFoundError('Missing required input(s):\n' + '\n'.join(missing))


FIXED7 = ['rs921067336', 'rs10209114', 'rs13109747', 'rs10017772',
          'rs11754021', 'rs16966563', 'rs34198557']


def select_fixed7(frame):
    """Select the seven displayed loci explicitly, regardless of eTable 2 length."""
    if frame['SNP'].duplicated().any():
        raise ValueError('Duplicate variant identifiers in the association summary')
    missing = sorted(set(FIXED7) - set(frame['SNP']))
    if missing:
        raise ValueError('Association summary lacks fixed-panel loci: ' + ', '.join(missing))
    return frame.set_index('SNP').loc[FIXED7].reset_index()
