"""BERT profiling runs: PE(--pe, default 1) x batch 1/64 x eager/compile, Chrome trace.

!! PROFILING ONLY — numbers captured here are NOT performance figures !!
FURIOSA_TORCH_PROFILE=trace plus the Profiler add overhead (the ViT 11-24 control
measured ~1.43x on eager forwards), so these runs stay separate from bench/runs.

Protocol per condition (fresh process, fresh cache, like bench/worker.py):
  set_fusion(--pe) -> cpu_fallback(False) -> cache_context(<cond>/cache)
  first call -> warmup x10 (both OUTSIDE the profiler)
  -> Profiler ON, 5 captured calls, each wrapped in RecordFunction('repeat_<i>')
Trace output: bench/profiles/<ts>/<cond>/trace.json — Chrome trace JSON, openable
directly in https://ui.perfetto.dev or chrome://tracing (no conversion needed).

Based on BERT/vitstyle/bert_profile_compile.py (2026-11-24), which produced
runs/profile_20261124_084351/b{16,64}.trace.json. FURIOSA_TORCH_PROFILE must be
set before the SDK session starts, so the parent sets it in the child's env.

Usage:
  /root/venv/bin/python bench/profile_bert.py                 # PE1, all 4 conditions
  /root/venv/bin/python bench/profile_bert.py --conds compile_b64,eager_b1
  /root/venv/bin/python bench/profile_bert.py --pe 4 --conds compile_b1
One PE setting per run (set_fusion is once-per-process); condition folders are
named <mode>_b<batch>_pe<pe> so summaries keep different-PE conditions apart.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEVICE = 'furiosa:0'
DEFAULT_PE = 1
WARMUP = 10          # outside the profiler, same count as the measurement protocol
CAPTURE = 5          # profiled calls (trace-size bound)
TIMEOUT_S = 1800
PROFILE_ENV = 'FURIOSA_TORCH_PROFILE'
PROFILE_LEVEL = 'trace'
CONDS = [('eager', 1), ('eager', 64), ('compile', 1), ('compile', 64)]


def run_case(mode, batch, pe, folder):
    import torch
    import furiosa.torch as ft
    from plugins import load_plugin
    if os.environ.get(PROFILE_ENV) != PROFILE_LEVEL:
        raise RuntimeError(f'{PROFILE_ENV}={PROFILE_LEVEL} must be set before the session starts')
    fusion = ft.set_fusion(pe)
    if fusion.num_fusion != pe:
        raise RuntimeError('set_fusion returned a different num_fusion than requested')
    cache = folder / 'cache'
    if cache.exists():
        raise RuntimeError('Never reuse an existing cache dir')
    plugin = load_plugin('bert')
    trace_path = folder / 'trace.json'
    with ft.config.cpu_fallback(False), ft.config.cache_context(str(cache), summary=False), \
         torch.inference_mode():
        if ft.config.get_cpu_fallback():
            raise RuntimeError('cpu_fallback must be False')
        prep = plugin.prepare(batch, {'bert_posid_int32': True})
        dev = torch.device(DEVICE)
        model = prep['model'].to(dev)
        inp = {k: v.to(dev) for k, v in prep['inputs'].items()}
        stream = ft.current_stream(DEVICE)
        runner = model if mode == 'eager' else torch.compile(model, backend=ft.backend)

        t0 = time.perf_counter()
        runner(**inp); stream.synchronize()          # first call (compile), outside profiler
        first_s = time.perf_counter() - t0
        for _ in range(WARMUP):                      # warmup, outside profiler
            runner(**inp); stream.synchronize()

        timings = []
        with ft.profiler.Profiler(str(trace_path)):
            for i in range(1, CAPTURE + 1):
                with ft.profiler.RecordFunction(f'repeat_{i}'):
                    t0 = time.perf_counter_ns()
                    out = runner(**inp)
                    stream.synchronize()
                    timings.append((time.perf_counter_ns() - t0) / 1e6)
        plugin.check(plugin.to_cpu(out), batch)
    return dict(trace=str(trace_path), first_call_s=round(first_s, 3), warmup=WARMUP,
                profiled_calls=CAPTURE, profiled_ms=[round(t, 3) for t in timings],
                note='profiler overhead included; not a performance number')


def child(mode, batch, pe, folder):
    folder = Path(folder)
    rec = dict(cond=f'{mode}_b{batch}_pe{pe}', mode=mode, batch=batch, pe=pe,
               profile_level=PROFILE_LEVEL, posid_int32=True)
    try:
        rec.update(status='ok', **run_case(mode, batch, pe, folder))
    except BaseException as e:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        head = str(e).strip().splitlines()
        rec.update(status='fail', error_type=type(e).__name__,
                   error_head=head[0][:300] if head else '')
    with open(folder.parent / 'results.jsonl', 'a') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def parent(conds, pe):
    run_dir = HERE / 'profiles' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    run_dir.mkdir(parents=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1')
    for k in ('TORCH_LOGS', 'FURIOSA_TORCH_LOG'):
        env.pop(k, None)
    env[PROFILE_ENV] = PROFILE_LEVEL     # before the child session starts
    for mode, batch in conds:
        cond = f'{mode}_b{batch}_pe{pe}'
        folder = run_dir / cond
        folder.mkdir()
        print(f'[{cond}] {PROFILE_LEVEL} ... ', end='', flush=True)
        t0 = time.perf_counter()
        try:
            with open(folder / 'child.log', 'w') as lf:
                subprocess.run([sys.executable, __file__, '--child', cond,
                                '--folder', str(folder)],
                               stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            with open(run_dir / 'results.jsonl', 'a') as f:
                f.write(json.dumps(dict(cond=cond, status='timeout', timeout_s=TIMEOUT_S)) + '\n')
        print(f'{time.perf_counter() - t0:.0f}s')
    print(f'\nresults: {run_dir}/results.jsonl')
    print(f'summary: python3 bench/profile_summary.py {run_dir}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--conds', default=','.join(f'{m}_b{b}' for m, b in CONDS),
                    help='comma list like eager_b1,compile_b64 (without the pe suffix)')
    ap.add_argument('--pe', type=int, default=DEFAULT_PE, choices=[1, 2, 4],
                    help='fusion PEs for the whole run (one set_fusion per process)')
    ap.add_argument('--child', help=argparse.SUPPRESS)
    ap.add_argument('--folder', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        rest, pe = a.child.rsplit('_pe', 1)
        mode, b = rest.rsplit('_b', 1)
        child(mode, int(b), int(pe), a.folder)
    else:
        want = a.conds.split(',')
        conds = [(m, b) for m, b in CONDS if f'{m}_b{b}' in want]
        parent(conds, a.pe)
