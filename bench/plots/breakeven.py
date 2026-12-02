"""Cumulative-time break-even: eager vs compile for each (model, batch, pe).

Cumulative cost of serving n calls from a cold process:
  T_mode(n) = first_call + sum of the first n steady calls
built from the measured sequence (median trial), extended with the per-trial median
beyond the measured 500 calls. The marked crossing is where compile's large one-time
compile cost is amortized; analytic estimate also printed:
  n* = (first_compile - first_eager) / (median_eager - median_compile)

  python bench/plots/breakeven.py RUN_DIR      # or --vit-legacy RUNDIR
"""
import itertools
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.plots import parse_and_load, conditions, save, MODE_COLORS  # noqa: E402


def median_trial(cs):
    """The trial whose repeat median is the median across trials."""
    meds = sorted(cs, key=lambda c: statistics.median(c['repeat']))
    return meds[len(meds) // 2]


def cumulative(case, n_max):
    seq = case['warmup'] + case['repeat']
    med = statistics.median(case['repeat'])
    total = case['first_call_ms']
    out = [total]
    for i in range(n_max):
        total += seq[i] if i < len(seq) else med
        out.append(total)
    return out


def main():
    cases, fig_dir = parse_and_load(__doc__)
    conds = conditions(cases)
    pairs = {}
    for (model, mode, batch, pe), cs in conds.items():
        pairs.setdefault((model, batch, pe), {})[mode] = cs
    for (model, batch, pe), modes in sorted(pairs.items()):
        if 'eager' not in modes or 'compile' not in modes:
            continue
        e, c = median_trial(modes['eager']), median_trial(modes['compile'])
        med_e = statistics.median(e['repeat'])
        med_c = statistics.median(c['repeat'])
        if med_e <= med_c:
            print(f'skip {model} b{batch} pe{pe}: eager not slower than compile')
            continue
        n_star = (c['first_call_ms'] - e['first_call_ms']) / (med_e - med_c)
        n_max = max(1000, int(n_star * 1.5))
        xs = range(n_max + 1)
        cum_e, cum_c = cumulative(e, n_max), cumulative(c, n_max)
        cross = next((i for i in xs if cum_c[i] <= cum_e[i]), None)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(list(xs), [v / 1000 for v in cum_e], color=MODE_COLORS['eager'], label='eager')
        ax.plot(list(xs), [v / 1000 for v in cum_c], color=MODE_COLORS['compile'], label='compile')
        if cross is not None:
            ax.axvline(cross, color='black', ls='--', lw=1.1)
            ax.annotate(f'break-even ≈ {cross} calls\n(analytic {n_star:,.0f})',
                        (cross, cum_e[cross] / 1000), fontsize=9, ha='left', va='bottom')
        ax.set_xlabel('calls served from a cold process (first call included)')
        ax.set_ylabel('cumulative time (s)')
        ax.set_title(f'{model} b{batch} pe{pe}: cumulative eager vs compile '
                     f'(median trial; first_call e={e["first_call_ms"]/1000:.1f}s '
                     f'c={c["first_call_ms"]/1000:.1f}s)')
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        save(fig, fig_dir, f'breakeven_{model}_b{batch}_pe{pe}.png')
        plt.close(fig)
        print(f'{model} b{batch} pe{pe}: crossing={cross} analytic={n_star:,.1f} '
              f'(med_e={med_e:.3f}ms med_c={med_c:.3f}ms)')


if __name__ == '__main__':
    main()
