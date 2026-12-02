"""Summaries for bench runs: trial_summary.csv + condition_summary.csv.

Representative value (fixed team protocol): per-trial MEDIAN of the 500 repeat calls,
then the MEDIAN over the 3 trials. Auxiliary: pooled mean +- sample SD, p95, p99.

Also reads a legacy ViT vit_scaling run (2026-11-18 protocol) with --vit-legacy:
formal_* cases, worker protocol >= 2 only, repeats trimmed to the FIRST 500 calls
so the numbers are comparable with the fixed 500-repeat protocol.

Usage:
  python bench/analyze.py RUN_DIR
  python bench/analyze.py --vit-legacy /root/262RCOSE45700-kjm/ViT/vit_scaling/runs/<run> --out OUT_DIR
"""
import argparse
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import read_json, write_csv, percentile  # noqa: E402

TRIM_REPEATS = 500


def load_bench_run(run):
    """One row dict per ok case: meta + warmup/repeat raw value lists."""
    cases = []
    for rj in sorted((Path(run) / 'cases').glob('*/result.json')):
        d = read_json(rj)
        if d.get('status') != 'ok':
            cases.append(dict(case_id=d.get('case_id', rj.parent.name), status=d.get('status'),
                              error=True))
            continue
        t = d['timings']
        cases.append(dict(
            case_id=d['case_id'], model=d['model'], mode=d['mode'], batch=d['batch'],
            pe=d['pe'], trial=d['trial'], status='ok',
            first_call_ms=d['first_call_ms'],
            warmup=[x['elapsed_ms'] for x in t if x['phase'] == 'warmup'],
            repeat=[x['elapsed_ms'] for x in t if x['phase'] == 'repeat']))
    return cases


LEGACY_CASE = re.compile(r'formal_p(\d+)_b(\d+)_(eager|compile)_t(\d+)_a(\d+)$')


def load_vit_legacy(run, trim=TRIM_REPEATS):
    """vit_scaling formal cases (worker protocol >= 2), repeats trimmed to first `trim`."""
    best = {}
    for rj in sorted((Path(run) / 'cases').glob('formal_*/result.json')):
        m = LEGACY_CASE.match(rj.parent.name)
        if not m:
            continue
        d = read_json(rj)
        if d.get('status') != 'ok' or d.get('worker_protocol', 1) < 2:
            continue
        pe, b, mode, trial, attempt = (int(m[1]), int(m[2]), m[3], int(m[4]), int(m[5]))
        key = (pe, b, mode, trial)
        if key in best and best[key][0] >= attempt:
            continue
        t = d['timings']
        first = next(x['elapsed_ms'] for x in t if x['phase'] == 'first')
        best[key] = (attempt, dict(
            case_id=rj.parent.name, model='vit_legacy_1118', mode=mode, batch=b, pe=pe,
            trial=trial, status='ok', first_call_ms=first,
            warmup=[x['elapsed_ms'] for x in t if x['phase'] == 'warmup'],
            repeat=[x['elapsed_ms'] for x in t if x['phase'] == 'repeat'][:trim]))
    return [v for _, v in sorted(best.values(), key=lambda x: x[1]['case_id'])]


def summarize(values):
    s = sorted(values)
    return dict(n=len(s), mean_ms=statistics.mean(s),
                stdev_ms=statistics.stdev(s) if len(s) > 1 else 0.0,
                median_ms=statistics.median(s), p95_ms=percentile(s, 95),
                p99_ms=percentile(s, 99), min_ms=s[0], max_ms=s[-1])


def trial_rows(cases):
    rows = []
    for c in cases:
        if c.get('status') != 'ok':
            continue
        rows.append(dict({k: c[k] for k in ['case_id', 'model', 'mode', 'batch', 'pe', 'trial']},
                         **summarize(c['repeat']), first_call_ms=c['first_call_ms'],
                         warmup_n=len(c['warmup']),
                         warmup_last_ms=c['warmup'][-1] if c['warmup'] else None))
    return rows


def condition_rows(cases):
    rows = []
    groups = {}
    for c in cases:
        if c.get('status') == 'ok':
            groups.setdefault((c['model'], c['mode'], c['batch'], c['pe']), []).append(c)
    for (model, mode, batch, pe), cs in sorted(groups.items()):
        medians = [statistics.median(c['repeat']) for c in cs]
        pooled = [v for c in cs for v in c['repeat']]
        rows.append(dict(model=model, mode=mode, batch=batch, pe=pe, trials=len(cs),
                         representative_ms=statistics.median(medians),   # median of trial medians
                         trial_medians_ms=[round(m, 6) for m in medians],
                         first_call_ms=[round(c['first_call_ms'], 3) for c in cs],
                         **{'pooled_' + k: v for k, v in summarize(pooled).items()}))
    return rows


TRIAL_FIELDS = ['case_id', 'model', 'mode', 'batch', 'pe', 'trial', 'n', 'mean_ms', 'stdev_ms',
                'median_ms', 'p95_ms', 'p99_ms', 'min_ms', 'max_ms', 'first_call_ms',
                'warmup_n', 'warmup_last_ms']
COND_FIELDS = ['model', 'mode', 'batch', 'pe', 'trials', 'representative_ms', 'trial_medians_ms',
               'first_call_ms', 'pooled_n', 'pooled_mean_ms', 'pooled_stdev_ms',
               'pooled_median_ms', 'pooled_p95_ms', 'pooled_p99_ms', 'pooled_min_ms',
               'pooled_max_ms']


def analyze(cases, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'trial_summary.csv', trial_rows(cases), TRIAL_FIELDS)
    write_csv(out / 'condition_summary.csv', condition_rows(cases), COND_FIELDS)
    skipped = [c['case_id'] for c in cases if c.get('status') != 'ok']
    print(f'wrote {out}/trial_summary.csv and condition_summary.csv '
          f'({sum(c.get("status") == "ok" for c in cases)} cases, skipped {skipped})')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', nargs='?', type=Path, help='bench run directory')
    p.add_argument('--vit-legacy', type=Path, help='vit_scaling run directory (2026-11-18)')
    p.add_argument('--out', type=Path, help='output dir (default: the run directory)')
    a = p.parse_args()
    if a.vit_legacy:
        cases = load_vit_legacy(a.vit_legacy)
        analyze(cases, a.out or Path('bench_vit_legacy_out'))
    elif a.run:
        cases = load_bench_run(a.run)
        analyze(cases, a.out or a.run)
    else:
        p.error('give RUN_DIR or --vit-legacy')


if __name__ == '__main__':
    main()
