"""One throughput instance (fresh process, own device, own fresh cache).

Schedule: first call -> warmup x10 -> touch ready, poll go (10 ms) -> repeat x500.
Every call is timed with common.timed_call (sync -> start -> forward -> sync -> stop)
and stored raw as phase/iteration/elapsed_ms. t_begin/t_end of the repeat section are
CLOCK_MONOTONIC so the parent can compute wall time across instances.
Inputs: plugin prepare() with sentence_offset = index * batch, so the instances of a
case together cover global sentence positions 0..total-1 (cyclic over 16) exactly like
bert_pe_throughput.py.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import read_json, timed_call  # noqa: E402
from plugins import load_plugin  # noqa: E402

os.environ.setdefault('HF_HUB_OFFLINE', '1')
for _v in ('TORCH_LOGS', 'FURIOSA_TORCH_LOG', 'FURIOSA_TORCH_PROFILE'):
    os.environ.pop(_v, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--index', type=int, required=True)
    a = p.parse_args()
    cfg = read_json(a.run / 'config.json')
    spec = next(w for w in read_json(a.run / 'manifest.json')['workers']
                if w['case_id'] == a.case)
    d = a.run / 'cases' / a.case
    i, B, pe = a.index, spec['batch'], spec['pe']
    device = spec['devices'][i]
    rec = dict(case_id=a.case, instance=i, device=device, pe=pe, batch=B, mode=spec['mode'],
               trial=spec['trial'], status='running', timings=[])
    try:
        import torch
        import furiosa.torch as ft
        fusion = ft.set_fusion(pe)   # once per process, before any device use
        rec['fusion'] = {k: getattr(fusion, k) for k in
                         ['num_fusion', 'num_pe_per_cluster', 'num_chips', 'num_clusters_per_chip']}
        if fusion.num_fusion != pe:
            raise RuntimeError('set_fusion returned a different num_fusion than requested')
        if not ft.is_available() or device not in ft.get_available_devices():
            raise RuntimeError(f'{device} unavailable; available={ft.get_available_devices()}')
        cache = d / f'cache_f{pe}_inst{i}'
        if cache.exists():
            raise RuntimeError('Never reuse an existing cache dir')
        plugin = load_plugin(spec['model'] if 'model' in spec else cfg['model'])
        with ft.config.cpu_fallback(False), ft.config.cache_context(str(cache), summary=False), \
             torch.inference_mode():
            if ft.config.get_cpu_fallback():
                raise RuntimeError('cpu_fallback must be False')
            rec['effective'] = dict(cpu_fallback=ft.config.get_cpu_fallback(),
                                    device_configuration=str(ft.get_device_configuration()))
            prep = plugin.prepare(B, dict(cfg, sentence_offset=i * B))
            rec['input_meta'] = prep['meta']
            dev = torch.device(device)
            model = prep['model'].to(dev)
            inp_cpu = prep['inputs']
            inp = ({k: v.to(dev) for k, v in inp_cpu.items()} if isinstance(inp_cpu, dict)
                   else inp_cpu.to(dev))
            stream = ft.current_stream(device)
            stream.synchronize()
            runner = (model if spec['mode'] == 'eager'
                      else torch.compile(model, backend=ft.backend))
            fn = lambda x: prep['call'](runner, x)

            out, first_ms, _ = timed_call(fn, inp, stream.synchronize)
            rec['first_call_ms'] = first_ms
            rec['timings'].append(dict(phase='first', iteration=1, elapsed_ms=first_ms))
            for n in range(1, spec['warmup'] + 1):
                out, ms, ok = timed_call(fn, inp, stream.synchronize)
                rec['timings'].append(dict(phase='warmup', iteration=n, elapsed_ms=ms))

            (d / f'ready{i}').touch()               # warmup done; wait for simultaneous start
            while not (d / 'go').exists():
                time.sleep(0.01)
            rec['t_begin_mono_ns'] = time.monotonic_ns()
            for n in range(1, spec['repeats'] + 1):
                out, ms, ok = timed_call(fn, inp, stream.synchronize)
                if not ok:
                    raise RuntimeError('invalid timing sample')
                rec['timings'].append(dict(phase='repeat', iteration=n, elapsed_ms=ms))
            rec['t_end_mono_ns'] = time.monotonic_ns()
            plugin.check(plugin.to_cpu(out), B)
            stream.synchronize()
        rec['status'] = 'ok'
    except BaseException as e:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        head = str(e).strip().splitlines()
        rec.update(status='fail', error_type=type(e).__name__,
                   error_head=head[0][:300] if head else '')
    (d / f'inst{i}.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return 0 if rec['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
