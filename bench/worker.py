"""One fresh-process measurement worker (model-independent).

Generalized from BERT/vitstyle/bert_worker.py. Per process:
  set_fusion(pe) once before any device use, cpu_fallback(False) asserted,
  fresh private cache_context (existing cache dir raises), inference_mode,
  schedule = first x1 -> warmup x10 -> repeat x500, every call timed by
  common.timed_call (sync -> start -> forward -> sync -> stop).
Raw per-call rows (phase/iteration/elapsed_ms) are stored in result.json.
Output of the first / last-warmup / last-repeat call is checked on CPU
outside the timer and the last repeat output is saved under outputs/.

The model is provided by a plugin (bench/plugins/<name>.py); see plugins/__init__.py.
"""
import argparse
import os
import signal
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import Events, now, read_json, write_json, sha256, timed_call  # noqa: E402
from plugins import load_plugin  # noqa: E402

CACHE_POLICY = 'fresh_process_private_sdk_cache_initially_absent_system_cold_unverified'
TIMING_SCOPE = 'cpu_dispatch_runner_and_current_stream_completion_excludes_external_prepost_transfers'

os.environ.setdefault('HF_HUB_OFFLINE', '1')
for _v in ('TORCH_LOGS', 'FURIOSA_TORCH_LOG', 'FURIOSA_TORCH_PROFILE'):
    os.environ.pop(_v, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--case', required=True)
    a = p.parse_args()
    cfg = read_json(a.run / 'config.json')
    spec = next(w for w in read_json(a.run / 'manifest.json')['workers'] if w['case_id'] == a.case)
    folder = a.run / 'cases' / a.case
    folder.mkdir(parents=True, exist_ok=False)
    ev = Events(folder / 'events.jsonl')
    B, pe = spec['batch'], spec['pe']
    r = dict(**{k: spec[k] for k in ['case_id', 'model', 'mode', 'batch', 'pe', 'trial']},
             status='running', started_utc=now(), timings=[], outputs={}, output_checks={},
             dtype='torch.bfloat16', cache_state=CACHE_POLICY, timing_scope=TIMING_SCOPE,
             script_sha256=sha256(Path(__file__)), inference_mode=True)

    def save():
        write_json(folder / 'result.json', r)

    def terminate(signum, frame):
        raise TimeoutError('Own worker received termination signal')
    signal.signal(signal.SIGTERM, terminate)
    save()
    try:
        import torch
        import furiosa.torch as ft
        fusion = ft.set_fusion(pe)   # once per process, before any device/stream/model use
        r['fusion'] = {k: getattr(fusion, k) for k in
                       ['num_fusion', 'num_pe_per_cluster', 'num_chips', 'num_clusters_per_chip']}
        if fusion.num_fusion != pe:
            raise RuntimeError('set_fusion returned a different num_fusion than requested')
        if not ft.is_available() or cfg['device'] not in ft.get_available_devices():
            raise RuntimeError('Allowed device unavailable')
        if torch._dynamo.config.suppress_errors or ft.backend.eager_fallback:
            raise RuntimeError('Error suppression/backend eager fallback must be disabled')
        cache = Path(spec['cache_path'])
        r.update(cache_path=str(cache), cache_existed_at_entry=cache.exists())
        if cache.exists():
            raise RuntimeError('Never reuse or delete an existing worker cache')

        plugin = load_plugin(spec['model'])
        with ft.config.cpu_fallback(False), ft.config.cache_context(str(cache), summary=False), \
             torch.inference_mode():
            r['effective'] = dict(
                cpu_fallback=ft.config.get_cpu_fallback(),
                device_configuration=str(ft.get_device_configuration()),
                compiler_config=str(ft.config.get_compiler_config()),
                backend_eager_fallback=ft.backend.eager_fallback,
                suppress_errors=torch._dynamo.config.suppress_errors,
                torch_version=torch.__version__)
            if r['effective']['cpu_fallback']:
                raise RuntimeError('cpu_fallback must be False')

            ev.emit('model_input_prepare_start')
            t0 = time.perf_counter_ns()
            prep = plugin.prepare(B, cfg)       # CPU model + CPU inputs + call/check fns
            r['input_meta'] = prep['meta']
            dev = torch.device(cfg['device'])
            model = prep['model'].to(dev)
            inp_cpu = prep['inputs']
            inp = ({k: v.to(dev) for k, v in inp_cpu.items()} if isinstance(inp_cpu, dict)
                   else inp_cpu.to(dev))         # H2D once, outside the timer
            stream = ft.current_stream(cfg['device'])
            stream.synchronize()
            if not stream.query():
                raise RuntimeError('Official completion query failed')
            r['model_input_prepare_ms'] = (time.perf_counter_ns() - t0) / 1e6
            ev.emit('model_input_prepare_end', elapsed_ms=r['model_input_prepare_ms'])

            ev.emit('runner_setup_start')
            t0 = time.perf_counter_ns()
            runner = model if spec['mode'] == 'eager' else torch.compile(model, backend=ft.backend)
            r['runner_setup_ms'] = (time.perf_counter_ns() - t0) / 1e6
            ev.emit('runner_setup_end', elapsed_ms=r['runner_setup_ms'])
            save()
            fn = lambda x: prep['call'](runner, x)

            def check_output(y, key, store):
                cpu = plugin.to_cpu(y)
                stream.synchronize()             # outside the timer
                m = plugin.check(cpu, B)
                r['output_checks'][key] = dict(**m, valid=True)
                if store:
                    target = a.run / 'outputs' / f'{a.case}_{key}.pt'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(cpu, target)
                    r['outputs'][key] = str(target)

            schedule = [('first', 1)] + \
                       [('warmup', i) for i in range(1, cfg['warmup'] + 1)] + \
                       [('repeat', i) for i in range(1, cfg['repeats'] + 1)]
            prev = None
            for phase, iteration in schedule:
                if phase != prev:
                    prev = phase
                    ev.emit('phase_start', phase=phase)
                    save()
                out, elapsed, valid = timed_call(fn, inp, stream.synchronize)
                r['timings'].append(dict(phase=phase, iteration=iteration, elapsed_ms=elapsed,
                                         timing_valid=valid))
                if not valid:
                    raise RuntimeError('invalid timing sample')
                if phase == 'first':
                    r['first_call_ms'] = elapsed
                    check_output(out, 'first', store=False)
                elif phase == 'warmup' and iteration == cfg['warmup']:
                    check_output(out, 'warmup_last', store=False)
                elif phase == 'repeat' and iteration == cfg['repeats']:
                    check_output(out, 'repeat_last', store=True)
            r['status'] = 'ok'
        r['cpu_fallback_after_context'] = ft.config.get_cpu_fallback()
    except Exception:
        r.update(status='error', error=traceback.format_exc())
        traceback.print_exc()
        ev.emit('worker_error')
    finally:
        r['ended_utc'] = now()
        save()
        ev.emit('worker_end', status=r['status'])
    return 0 if r['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
