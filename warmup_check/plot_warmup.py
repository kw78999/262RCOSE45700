"""Per-iteration warmup->repeat latency curves for BERT/ViT/ResNet (read-only inputs)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('/root/262RCOSE45700-msi/warmup_check')
OUT.mkdir(exist_ok=True)

BERT = Path('/root/262RCOSE45700-msi/BERT/vitstyle/runs/20261110T140237Z-61d998/cases')
VIT = Path('/root/262RCOSE45700-kjm/ViT/vit_scaling/runs/20261118T081725Z-a6c274/cases')
RES = Path('/root/Resnet/Phase_2/results/matrix-f1-20261125/jobs')


def from_result_json(path):
    t = json.load(open(path))['timings']
    w = [r['elapsed_ms'] for r in t if r['phase'] == 'warmup']
    rep = [r['elapsed_ms'] for r in t if r['phase'] == 'repeat']
    return w, rep


def from_samples_csv(path):
    w, rep = [], []
    for r in csv.DictReader(open(path)):
        if r['scope'] != 'forward_to_cpu':
            continue
        if r['phase'] == 'warmup':
            w.append(float(r['elapsed_ms']))
        elif r['phase'] == 'repeat':
            rep.append(float(r['elapsed_ms']))
    return w, rep


def draw(name, title, series, note):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    for ax, (mode, (w, rep)) in zip(axes, series.items()):
        nw = len(w)
        xs_w = range(1, nw + 1)
        xs_r = range(nw + 1, nw + len(rep) + 1)
        ax.plot(list(xs_w), w, '.-', ms=3, lw=0.8, color='#d62728', label=f'warmup (n={nw})')
        ax.plot(list(xs_r), rep, '.-', ms=3, lw=0.8, color='#1f77b4', label=f'repeat (n={len(rep)})')
        ax.axvline(10, color='black', ls='--', lw=1.2, label='iteration 10')
        if nw != 10:
            ax.axvline(nw + 0.5, color='gray', ls=':', lw=1.2, label=f'warmup end ({nw})')
        ax.set_title(f'{mode}', fontsize=10)
        ax.set_ylabel('elapsed_ms')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel('call index after first call (warmup then repeat)')
    fig.suptitle(f'{title}\n{note}', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT / name
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print('wrote', out)


draw('bert_warmup_b1.png',
     'BERT SST-2 b1, fusion default(1PE) — run 20261110T140237Z-61d998, trial 1',
     {'eager': from_result_json(BERT / 'performance_eager_b1_t1/result.json'),
      'compile': from_result_json(BERT / 'performance_compile_b1_t1/result.json')},
     'source: cases/performance_{mode}_b1_t1/result.json, timings[].phase/elapsed_ms')

draw('vit_warmup_p1b1.png',
     'ViT b1, PE1 — vit_scaling run 20261118T081725Z-a6c274, formal t1_a2 (worker v2)',
     {'eager': from_result_json(VIT / 'formal_p1_b1_eager_t1_a2/result.json'),
      'compile': from_result_json(VIT / 'formal_p1_b1_compile_t1_a2/result.json')},
     'source: cases/formal_p1_b1_{mode}_t1_a2/result.json, timings[].phase/elapsed_ms')

draw('resnet_warmup_f1b1.png',
     'ResNet50 b1, fusion 1 — matrix-f1-20261125, trial 1 (scope forward_to_cpu)',
     {'eager': from_samples_csv(RES / 'eager-b1-t1/samples.csv'),
      'compile': from_samples_csv(RES / 'compile-b1-t1/samples.csv')},
     'source: jobs/{mode}-b1-t1/samples.csv, scope=forward_to_cpu, phase/elapsed_ms')
