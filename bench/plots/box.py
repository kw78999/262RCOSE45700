"""Per-condition violin + box plot of the repeat calls, trials marked separately.

One figure per (model, mode): x = condition (b{batch} pe{pe}), violin over the pooled
repeat values, a narrow boxplot on top, and each trial's median drawn as a numbered
point so between-trial spread stays visible.

  python bench/plots/box.py RUN_DIR            # or --vit-legacy RUNDIR
"""
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.plots import parse_and_load, conditions, save, TRIAL_COLORS  # noqa: E402


def main():
    cases, fig_dir = parse_and_load(__doc__)
    conds = conditions(cases)
    groups = {}
    for (model, mode, batch, pe), cs in conds.items():
        groups.setdefault((model, mode), []).append((batch, pe, cs))
    for (model, mode), items in sorted(groups.items()):
        items.sort(key=lambda x: (x[1], x[0]))      # by pe then batch
        fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(items), 5))
        data = [[v for c in cs for v in c['repeat']] for _, _, cs in items]
        pos = list(range(1, len(items) + 1))
        vp = ax.violinplot(data, positions=pos, widths=0.8, showextrema=False)
        for body in vp['bodies']:
            body.set_alpha(0.3)
        ax.boxplot(data, positions=pos, widths=0.25, showfliers=False,
                   medianprops=dict(color='black'))
        for x, (_, _, cs) in zip(pos, items):
            for c in cs:
                t = c['trial']
                med = statistics.median(c['repeat'])
                color = TRIAL_COLORS[(t - 1) % len(TRIAL_COLORS)]
                ax.plot([x + 0.18], [med], 'o', ms=5, color=color)
                ax.annotate(f't{t}', (x + 0.24, med), fontsize=7, color=color,
                            va='center')
        ax.set_xticks(pos)
        ax.set_xticklabels([f'b{b} pe{p}' for b, p, _ in items])
        ax.set_ylabel('repeat elapsed_ms')
        ax.set_title(f'{model} {mode}: repeat distribution per condition '
                     '(violin=pooled, points=trial medians)')
        ax.grid(alpha=0.3, axis='y')
        fig.tight_layout()
        save(fig, fig_dir, f'box_{model}_{mode}.png')
        plt.close(fig)


if __name__ == '__main__':
    main()
