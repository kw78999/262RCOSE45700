"""Shared helpers for the bench plot scripts (matplotlib required).

Every plot script takes either a bench run directory or --vit-legacy RUNDIR
(the 2026-11-18 vit_scaling run, repeats trimmed to the first 500 calls)
and writes PNGs into <out>/figures (default: the run directory).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

TRIAL_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b']
MODE_COLORS = {'eager': '#d62728', 'compile': '#1f77b4'}


def parse_and_load(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('run', nargs='?', type=Path, help='bench run directory')
    p.add_argument('--vit-legacy', type=Path, help='vit_scaling run dir (11-18), repeats cut to 500')
    p.add_argument('--out', type=Path, help='output base dir (default: the run dir)')
    a = p.parse_args()
    if a.vit_legacy:
        cases = analyze.load_vit_legacy(a.vit_legacy)
        out = a.out or Path('bench_vit_legacy_out')
    elif a.run:
        cases = analyze.load_bench_run(a.run)
        out = a.out or a.run
    else:
        p.error('give RUN_DIR or --vit-legacy')
    cases = [c for c in cases if c.get('status') == 'ok']
    fig_dir = Path(out) / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    return cases, fig_dir


def conditions(cases):
    """{(model, mode, batch, pe): [case, ...]} sorted by trial."""
    g = {}
    for c in cases:
        g.setdefault((c['model'], c['mode'], c['batch'], c['pe']), []).append(c)
    return {k: sorted(v, key=lambda c: c['trial']) for k, v in sorted(g.items())}


def label(key):
    model, mode, batch, pe = key
    return f'{model} {mode} b{batch} pe{pe}'


def save(fig, fig_dir, name):
    out = fig_dir / name
    fig.savefig(out, dpi=140)
    print('wrote', out)
