"""Throughput plots for tp_* runs.

  tp_throughput.png : per (total, mode) group — bar at the trial-median throughput
                      per config (4x1/2x2/1x4) with the 3 trial values as points
  tp_latency_<total>_<mode>.png : per-instance repeat-latency box/violin per config

Usage: python bench/plots/throughput.py bench/runs/<tp run> [--out OUT]
"""
import argparse
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.plots import save, TRIAL_COLORS, MODE_COLORS  # noqa: E402
import bench.throughput_analyze as ta  # noqa: E402

CONFIG_ORDER = ['4x1', '2x2', '1x4']


def order(cfg):
    return CONFIG_ORDER.index(cfg) if cfg in CONFIG_ORDER else 99


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    out = Path(a.out) if a.out else a.run
    fig_dir = out / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    ok = [c for c in ta.load(a.run) if c['status'] == 'ok']
    if not ok:
        raise SystemExit('no ok cases')

    # 1) throughput per config, grouped by (total, mode)
    groups = {}
    for c in ok:
        groups.setdefault((c['total'], c['mode']), {}).setdefault(c['config'], []).append(c)
    keys = sorted(groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(1.5 + 3.2 * len(keys), 4.8), squeeze=False)
    for ax, key in zip(axes[0], keys):
        total, mode = key
        cfgs = sorted(groups[key], key=order)
        xs = range(len(cfgs))
        meds = [statistics.median([c['throughput_per_s'] for c in groups[key][cfg]])
                for cfg in cfgs]
        ax.bar(list(xs), meds, 0.55, color=MODE_COLORS.get(mode, '#555'), alpha=0.5)
        for x, cfg in zip(xs, cfgs):
            for c in groups[key][cfg]:
                ax.plot([x], [c['throughput_per_s']], 'o', ms=5,
                        color=TRIAL_COLORS[(c['trial'] - 1) % len(TRIAL_COLORS)])
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f'{cfg}\nb{groups[key][cfg][0]["batch"]}' for cfg in cfgs])
        ax.set_title(f'total {total} · {mode}', fontsize=10)
        ax.grid(alpha=0.3, axis='y')
    axes[0][0].set_ylabel('sentences / s (bar = trial median, points = trials)')
    fig.suptitle('PE-partition throughput: fusion x instances (same total sentences)')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, fig_dir, 'tp_throughput.png')
    plt.close(fig)

    # 2) per-instance latency distribution per (total, mode)
    for (total, mode), by_cfg in sorted(groups.items()):
        cfgs = sorted(by_cfg, key=order)
        cols = []
        labels = []
        for cfg in cfgs:
            cs = sorted(by_cfg[cfg], key=lambda c: c['trial'])
            insts = {}
            for c in cs:
                for v in c['instances']:
                    insts.setdefault(v['instance'], []).extend(v['repeat'])
            for i in sorted(insts):
                cols.append(insts[i])
                labels.append(f'{cfg}\ninst{i}')
        fig, ax = plt.subplots(figsize=(1.8 + 1.1 * len(cols), 4.8))
        pos = list(range(1, len(cols) + 1))
        vp = ax.violinplot(cols, positions=pos, widths=0.8, showextrema=False)
        for body in vp['bodies']:
            body.set_alpha(0.3)
        ax.boxplot(cols, positions=pos, widths=0.25, showfliers=False,
                   medianprops=dict(color='black'))
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel('repeat elapsed_ms (all trials pooled)')
        ax.set_title(f'total {total} · {mode}: per-instance latency during concurrent repeats')
        ax.grid(alpha=0.3, axis='y')
        fig.tight_layout()
        save(fig, fig_dir, f'tp_latency_t{total}_{mode}.png')
        plt.close(fig)


if __name__ == '__main__':
    main()
