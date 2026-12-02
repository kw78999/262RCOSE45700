"""Per-iteration latency curves: warmup then repeat, dashed line at iteration 10.

One figure per condition (model, mode, batch, pe); each trial is its own curve.
x = call index after the first call (warmup 1..W, then repeats W+1..W+R).

  python bench/plots/iterations.py RUN_DIR     # or --vit-legacy RUNDIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.plots import parse_and_load, conditions, label, save, TRIAL_COLORS  # noqa: E402


def main():
    cases, fig_dir = parse_and_load(__doc__)
    for key, cs in conditions(cases).items():
        model, mode, batch, pe = key
        fig, ax = plt.subplots(figsize=(10, 4.5))
        warmup_ns = set()
        for c in cs:
            t = c['trial']
            color = TRIAL_COLORS[(t - 1) % len(TRIAL_COLORS)]
            w, rep = c['warmup'], c['repeat']
            warmup_ns.add(len(w))
            xs = list(range(1, len(w) + len(rep) + 1))
            ax.plot(xs, w + rep, '-', lw=0.7, color=color, label=f'trial {t}')
            ax.plot(xs[:len(w)], w, '.', ms=3, color=color)
        ax.axvline(10, color='black', ls='--', lw=1.2, label='iteration 10')
        for n in sorted(warmup_ns):
            if n != 10:
                ax.axvline(n + 0.5, color='gray', ls=':', lw=1.0, label=f'warmup end ({n})')
        ax.set_xlabel('call index after first call (warmup then repeat)')
        ax.set_ylabel('elapsed_ms')
        ax.set_title(f'{label(key)}: per-iteration latency (dots = warmup)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        save(fig, fig_dir, f'iter_{model}_{mode}_b{batch}_pe{pe}.png')
        plt.close(fig)


if __name__ == '__main__':
    main()
