"""First call (compile/load included) vs steady-state median, per condition.

Grouped bars on a log scale: first call of each trial (lighter bars, seconds->ms)
next to the steady-state representative (median of trial medians). The gap is the
one-time cost a deployment pays before reaching the steady state.

  python bench/plots/first_call.py RUN_DIR     # or --vit-legacy RUNDIR
"""
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.plots import parse_and_load, conditions, save, MODE_COLORS  # noqa: E402


def main():
    cases, fig_dir = parse_and_load(__doc__)
    conds = conditions(cases)
    by_model = {}
    for key, cs in conds.items():
        by_model.setdefault(key[0], []).append((key, cs))
    for model, items in sorted(by_model.items()):
        items.sort(key=lambda x: (x[0][3], x[0][2], x[0][1]))   # pe, batch, mode
        fig, ax = plt.subplots(figsize=(2.2 + 1.5 * len(items), 5))
        xticks, xlabels = [], []
        for i, (key, cs) in enumerate(items):
            _, mode, batch, pe = key
            color = MODE_COLORS.get(mode, '#555555')
            firsts = [c['first_call_ms'] for c in cs]
            steady = statistics.median([statistics.median(c['repeat']) for c in cs])
            for j, f in enumerate(firsts):
                ax.bar(i - 0.18 + 0.12 * j, f, width=0.11, color=color, alpha=0.35)
            ax.bar(i + 0.22, steady, width=0.2, color=color)
            ax.annotate(f'x{max(firsts) / steady:,.0f}', (i, max(firsts)), fontsize=7,
                        ha='center', va='bottom')
            xticks.append(i)
            xlabels.append(f'{mode}\nb{batch} pe{pe}')
        ax.set_yscale('log')
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.set_ylabel('ms (log scale)')
        ax.set_title(f'{model}: first call per trial (light) vs steady-state median (solid); '
                     'label = first/steady ratio')
        ax.grid(alpha=0.3, axis='y')
        fig.tight_layout()
        save(fig, fig_dir, f'first_call_{model}.png')
        plt.close(fig)


if __name__ == '__main__':
    main()
