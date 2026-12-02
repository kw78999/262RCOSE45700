"""Summaries for throughput (tp_*) runs.

Recomputes everything from cases/*/inst*.json (results.jsonl is not required):
  tp_instance_summary.csv : one row per instance (latency stats over 500 repeats)
  tp_trial_summary.csv    : one row per case  (throughput, wall, begin skew)
  tp_condition_summary.csv: one row per (total, config, mode)
                            representative = MEDIAN of the trial throughputs

Usage: python3 bench/throughput_analyze.py bench/runs/<tp run> [--out OUT]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import read_json, write_csv, percentile  # noqa: E402


def load(run):
    run = Path(run)
    spec_by_case = {w['case_id']: w for w in read_json(run / 'manifest.json')['workers']}
    cases = []
    for d in sorted((run / 'cases').iterdir()):
        spec = spec_by_case.get(d.name)
        if spec is None:
            continue
        insts = []
        for i in range(spec['n_instances']):
            f = d / f'inst{i}.json'
            if not f.exists():
                insts = None
                break
            insts.append(json.loads(f.read_text()))
        if insts is None or any(v['status'] != 'ok' for v in insts):
            cases.append(dict(spec, status='fail'))
            continue
        for v in insts:
            v['repeat'] = [t['elapsed_ms'] for t in v['timings'] if t['phase'] == 'repeat']
        begin = min(v['t_begin_mono_ns'] for v in insts)
        end = max(v['t_end_mono_ns'] for v in insts)
        cases.append(dict(spec, status='ok', instances=insts,
                          wall_s=(end - begin) / 1e9,
                          begin_skew_ms=(max(v['t_begin_mono_ns'] for v in insts) - begin) / 1e6,
                          sentences=spec['n_instances'] * spec['batch'] * spec['repeats']))
    for c in cases:
        if c['status'] == 'ok':
            c['throughput_per_s'] = c['sentences'] / c['wall_s']
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    out = Path(a.out) if a.out else a.run
    out.mkdir(parents=True, exist_ok=True)
    cases = load(a.run)
    ok = [c for c in cases if c['status'] == 'ok']

    inst_rows = []
    for c in ok:
        for v in c['instances']:
            s = sorted(v['repeat'])
            inst_rows.append(dict(case_id=c['case_id'], total=c['total'], config=c['config'],
                                  mode=c['mode'], trial=c['trial'], instance=v['instance'],
                                  device=v['device'], batch=c['batch'], n=len(s),
                                  mean_ms=statistics.mean(s), stdev_ms=statistics.stdev(s),
                                  median_ms=statistics.median(s), p95_ms=percentile(s, 95),
                                  p99_ms=percentile(s, 99),
                                  first_call_ms=v['first_call_ms']))
    write_csv(out / 'tp_instance_summary.csv', inst_rows,
              ['case_id', 'total', 'config', 'mode', 'trial', 'instance', 'device', 'batch',
               'n', 'mean_ms', 'stdev_ms', 'median_ms', 'p95_ms', 'p99_ms', 'first_call_ms'])

    trial_rows = [dict(case_id=c['case_id'], total=c['total'], config=c['config'],
                       mode=c['mode'], trial=c['trial'], n_instances=c['n_instances'],
                       batch=c['batch'], sentences=c['sentences'], wall_s=c['wall_s'],
                       begin_skew_ms=c['begin_skew_ms'],
                       throughput_per_s=c['throughput_per_s']) for c in ok]
    write_csv(out / 'tp_trial_summary.csv', trial_rows,
              ['case_id', 'total', 'config', 'mode', 'trial', 'n_instances', 'batch',
               'sentences', 'wall_s', 'begin_skew_ms', 'throughput_per_s'])

    cond_rows = []
    groups = {}
    for c in ok:
        groups.setdefault((c['total'], c['config'], c['mode']), []).append(c)
    for (total, config, mode), cs in sorted(groups.items()):
        tps = [c['throughput_per_s'] for c in sorted(cs, key=lambda c: c['trial'])]
        cond_rows.append(dict(total=total, config=config, mode=mode, trials=len(cs),
                              throughput_median_per_s=statistics.median(tps),
                              throughput_trials_per_s=[round(t, 2) for t in tps],
                              pe=cs[0]['pe'], n_instances=cs[0]['n_instances'],
                              batch=cs[0]['batch']))
    write_csv(out / 'tp_condition_summary.csv', cond_rows,
              ['total', 'config', 'mode', 'trials', 'throughput_median_per_s',
               'throughput_trials_per_s', 'pe', 'n_instances', 'batch'])

    failed = [c['case_id'] for c in cases if c['status'] != 'ok']
    print(f'wrote tp_instance/tp_trial/tp_condition_summary.csv under {out} '
          f'({len(ok)} cases ok, failed {failed})')
    for r in cond_rows:
        print(f"t{r['total']} {r['config']:>3s} {r['mode']:7s} "
              f"median {r['throughput_median_per_s']:8.1f}/s  trials {r['throughput_trials_per_s']}")


if __name__ == '__main__':
    main()
