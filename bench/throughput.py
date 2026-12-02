"""PE-partition throughput runs ("나누기"): 4 PEs split into concurrent instances.

Replaces BERT/vitstyle/bert_pe_throughput.py under the unified bench protocol:
  configs: 4x1 (fusion 4, 1 instance), 2x2, 1x4 — batch = total sentences / instances
  per instance (own process, own device furiosa:{i}, own fresh cache):
    first call -> warmup x10 -> BARRIER -> repeat x500, every call timed with
    common.timed_call and stored raw (phase/iteration/elapsed_ms)
  barrier: instances touch a ready file after warmup; the parent touches go when
    all are ready; the repeat section therefore starts simultaneously
  throughput = total sentences processed (instances x batch x repeats)
               / wall seconds (earliest t_begin .. latest t_end, CLOCK_MONOTONIC)
  3 independent trials; eager and compile both.

Usage:
  /root/venv/bin/python bench/throughput.py --model bert                # full grid
  /root/venv/bin/python bench/throughput.py --model bert --totals 16 \
      --configs 1x4 --modes compile --trials 1 [--dry-run]
Summary: python3 bench/throughput_analyze.py bench/runs/<tp run>
"""
import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import now, write_json  # noqa: E402

CONFIGS = {'4x1': (4, 1), '2x2': (2, 2), '1x4': (1, 4)}   # label -> (fusion, instances)
READY_TIMEOUT_S = 1800
RUN_TIMEOUT_S = 3600


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--totals', default='16,64')
    p.add_argument('--configs', default='4x1,2x2,1x4')
    p.add_argument('--modes', default='eager,compile')
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeats', type=int, default=500)
    p.add_argument('--out', type=Path, default=HERE / 'runs')
    p.add_argument('--bert-posid-int32', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def smi_busy():
    try:
        p = subprocess.run(['furiosa-smi', 'ps'], capture_output=True, text=True, timeout=30)
        return p.returncode != 0 or any(
            line.strip().startswith('|') and line.strip().split('|')[1].strip().isdigit()
            for line in p.stdout.splitlines())
    except Exception:
        return True


def run_case(run, spec, env):
    d = run / 'cases' / spec['case_id']
    d.mkdir(parents=True, exist_ok=False)
    go = d / 'go'
    rec = dict({k: spec[k] for k in ['case_id', 'total', 'config', 'pe', 'n_instances',
                                     'batch', 'mode', 'trial', 'devices']})
    if smi_busy():
        rec.update(status='held', reason='NPU in use by another process (or furiosa-smi failed)')
        return rec
    procs = []
    for i in range(spec['n_instances']):
        cmd = [sys.executable, '-u', str(HERE / 'throughput_worker.py'),
               '--run', str(run), '--case', spec['case_id'], '--index', str(i)]
        log = (d / f'inst{i}.log').open('w')
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                       start_new_session=True), log))
    try:
        t0 = time.monotonic()
        while not all((d / f'ready{i}').exists() for i in range(spec['n_instances'])):
            if any(p.poll() is not None for p, _ in procs):
                raise RuntimeError('an instance exited before ready (see inst*.log)')
            if time.monotonic() - t0 > READY_TIMEOUT_S:
                raise TimeoutError(f'ready timeout {READY_TIMEOUT_S}s')
            time.sleep(0.1)
        rec['go_mono_ns'] = time.monotonic_ns()
        go.touch()                                   # simultaneous start of the repeat section
        for p, _ in procs:
            p.wait(timeout=RUN_TIMEOUT_S)
        insts = {i: json.loads((d / f'inst{i}.json').read_text())
                 for i in range(spec['n_instances'])}
        if all(v['status'] == 'ok' for v in insts.values()):
            begin = min(v['t_begin_mono_ns'] for v in insts.values())
            end = max(v['t_end_mono_ns'] for v in insts.values())
            rec['wall_s'] = (end - begin) / 1e9
            rec['sentences'] = spec['n_instances'] * spec['batch'] * spec['repeats']
            rec['throughput_per_s'] = rec['sentences'] / rec['wall_s']
            rec['status'] = 'ok'
        else:
            rec.update(status='fail',
                       failed_instances=[i for i, v in insts.items() if v['status'] != 'ok'])
    except BaseException as e:  # noqa: BLE001
        rec.update(status='fail', error=repr(e))
        for p, _ in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        if isinstance(e, KeyboardInterrupt):
            raise
    finally:
        for _, log in procs:
            log.close()
    return rec


def main():
    a = parse_args()
    totals = [int(x) for x in a.totals.split(',')]
    labels = [c for c in a.configs.split(',') if c in CONFIGS]
    modes = a.modes.split(',')
    bad = [t for t in totals if any(t % CONFIGS[c][1] for c in labels)]
    if bad:
        raise SystemExit(f'totals {bad} not divisible by instance counts of {labels}')
    run_id = 'tp_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(3)
    run = a.out / run_id
    run.mkdir(parents=True, exist_ok=False)
    cfg = dict(run_id=run_id, type='throughput', model=a.model, warmup=a.warmup,
               repeats=a.repeats, totals=totals, configs={c: CONFIGS[c] for c in labels},
               modes=modes, trials=a.trials, bert_posid_int32=a.bert_posid_int32,
               created_utc=now(),
               protocol='warmup10_repeat500_fresh_process_fresh_cache_3trials_barrier_start',
               throughput='instances*batch*repeats / (latest_end - earliest_begin), CLOCK_MONOTONIC')
    write_json(run / 'config.json', cfg)

    specs = []
    for trial in range(1, a.trials + 1):
        for total in totals:
            for label in labels:
                for mode in modes:
                    pe, n = CONFIGS[label]
                    specs.append(dict(case_id=f't{total}_{label}_{mode}_t{trial}', total=total,
                                      config=label, pe=pe, n_instances=n, batch=total // n,
                                      mode=mode, trial=trial, warmup=a.warmup, repeats=a.repeats,
                                      devices=[f'furiosa:{i}' for i in range(n)]))
    write_json(run / 'manifest.json', dict(run_id=run_id, workers=specs, status='created'))

    env = dict(os.environ, HF_HUB_OFFLINE='1')
    for k in ('TORCH_LOGS', 'FURIOSA_TORCH_LOG', 'FURIOSA_TORCH_PROFILE'):
        env.pop(k, None)
    print(f'BENCH_RUN {run}', flush=True)
    for spec in specs:
        print(('PLAN ' if a.dry_run else 'START ') + spec['case_id'], flush=True)
        if a.dry_run:
            continue
        rec = run_case(run, spec, env)
        with (run / 'results.jsonl').open('a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        status = rec.get('status')
        extra = f" {rec['throughput_per_s']:.1f}/s" if status == 'ok' else ''
        print(f'END {spec["case_id"]} {status}{extra}', flush=True)
        if status == 'held':
            print('NPU_BUSY: stopping', flush=True)
            break
    write_json(run / 'manifest.json',
               dict(run_id=run_id, workers=specs,
                    status='dry_run' if a.dry_run else 'finished', ended_utc=now()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
