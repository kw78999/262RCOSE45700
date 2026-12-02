"""Summarize Furiosa Chrome-trace files: NPU ops / busy time / gaps per forward.

Input traces are Chrome trace JSON (as written by furiosa.torch.profiler.Profiler;
openable in https://ui.perfetto.dev or chrome://tracing). NPU execution shows up as
complete events ('ph'=='X') named 'npu<i>pe<j>::Task::<RecordFunction label>', so a
profiled call wrapped in RecordFunction('repeat_<i>') can be grouped by its label.

Per forward (averaged over the captured repeats of one trace):
  npu_ops    : number of NPU Task events
  npu_busy_ms: union of their [ts, ts+dur) intervals (overlaps across PEs merged)
  span_ms    : last NPU end - first NPU start
  gap_ms     : span - busy  (idle NPU inside the forward: host call cost between ops)
  gap_ratio  : gap / span
  host_ms    : duration of the host-side RecordFunction event (same label)
  npu_share  : busy / host (fraction of the host call spent computing on the NPU)

Usage:
  python3 bench/profile_summary.py RUN_DIR          # bench/profiles/<ts>/ layout
  python3 bench/profile_summary.py --trace compile_b16=path/to/trace.json \
      --trace compile_b64=... [--out OUT_DIR] [--plot]
--plot writes npu_vs_gap.png (needs matplotlib). CSV: OUT_DIR/profile_summary.csv.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import write_csv  # noqa: E402

NPU_TASK = re.compile(r'^npu\d+pe\d+::Task::(.+)$')


def union_ms(intervals):
    total = 0.0
    cur_s = cur_e = None
    for s, e in sorted(intervals):
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    if cur_s is not None:
        total += cur_e - cur_s
    return total / 1000.0          # trace ts/dur are microseconds


def summarize_trace(path):
    raw = json.loads(Path(path).read_text())
    events = raw['traceEvents'] if isinstance(raw, dict) else raw
    npu, host = {}, {}
    for e in events:
        if e.get('ph') != 'X' or e.get('dur') is None:
            continue
        m = NPU_TASK.match(e.get('name', ''))
        if m:
            npu.setdefault(m.group(1), []).append((e['ts'], e['ts'] + e['dur']))
        elif '::' not in e['name']:
            host.setdefault(e['name'], []).append(e['dur'] / 1000.0)
    rows = []
    for label, iv in sorted(npu.items()):
        span = (max(e for _, e in iv) - min(s for s, _ in iv)) / 1000.0
        busy = union_ms(iv)
        host_ms = sum(host.get(label, [])) or None
        rows.append(dict(label=label, npu_ops=len(iv), npu_busy_ms=busy, span_ms=span,
                         gap_ms=span - busy, host_ms=host_ms))
    if not rows:
        raise RuntimeError(f'no npu*::Task:: events in {path}')
    return rows


def condition_summary(name, per_call):
    mean = lambda k: statistics.mean(r[k] for r in per_call)
    hosts = [r['host_ms'] for r in per_call if r['host_ms'] is not None]
    host = statistics.mean(hosts) if hosts else None
    busy, span = mean('npu_busy_ms'), mean('span_ms')
    return dict(cond=name, calls=len(per_call), npu_ops=mean('npu_ops'),
                npu_busy_ms=busy, span_ms=span, gap_ms=span - busy,
                gap_ratio=(span - busy) / span if span else None,
                host_ms=host, npu_share=busy / host if host else None)


def plot(rows, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(2 + 1.6 * len(rows), 5))
    xs = range(len(rows))
    ax.bar(xs, [r['npu_busy_ms'] for r in rows], 0.6, label='NPU busy', color='#1f77b4')
    ax.bar(xs, [r['gap_ms'] for r in rows], 0.6,
           bottom=[r['npu_busy_ms'] for r in rows], label='gap (host cost between ops)',
           color='#d62728', alpha=0.7)
    for x, r in zip(xs, rows):
        ax.annotate(f"{r['npu_ops']:.0f} ops\ngap {100 * (r['gap_ratio'] or 0):.0f}%",
                    (x, r['span_ms']), ha='center', va='bottom', fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r['cond'] for r in rows], fontsize=9)
    ax.set_ylabel('ms per forward (profiled; not a performance number)')
    ax.set_title('NPU busy vs inter-op gap per forward')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    out = Path(out_dir) / 'npu_vs_gap.png'
    fig.savefig(out, dpi=140)
    print('wrote', out)


FIELDS = ['cond', 'calls', 'npu_ops', 'npu_busy_ms', 'span_ms', 'gap_ms', 'gap_ratio',
          'host_ms', 'npu_share']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?', type=Path, help='bench/profiles/<ts> dir (cond/trace.json)')
    ap.add_argument('--trace', action='append', default=[], metavar='NAME=PATH')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()
    traces = [(n, Path(p)) for n, p in (t.split('=', 1) for t in a.trace)]
    if a.run:
        traces += [(d.name, d / 'trace.json') for d in sorted(a.run.iterdir())
                   if (d / 'trace.json').exists()]
    if not traces:
        ap.error('give RUN_DIR or --trace NAME=PATH')
    out = Path(a.out) if a.out else (a.run if a.run else Path('.'))
    out.mkdir(parents=True, exist_ok=True)
    rows = [condition_summary(name, summarize_trace(path)) for name, path in traces]
    write_csv(Path(out) / 'profile_summary.csv', rows, FIELDS)
    w = max(len(r['cond']) for r in rows)
    print(f'{"cond":{w}s}  {"ops":>6s}  {"busy_ms":>8s}  {"span_ms":>8s}  {"gap_ms":>7s}  '
          f'{"gap%":>5s}  {"host_ms":>8s}  {"npu%":>5s}')
    for r in rows:
        print(f'{r["cond"]:{w}s}  {r["npu_ops"]:6.1f}  {r["npu_busy_ms"]:8.3f}  '
              f'{r["span_ms"]:8.3f}  {r["gap_ms"]:7.3f}  {100 * (r["gap_ratio"] or 0):5.1f}  '
              + (f'{r["host_ms"]:8.3f}  {100 * r["npu_share"]:5.1f}' if r['host_ms']
                 else f'{"-":>8s}  {"-":>5s}'))
    print(f'wrote {Path(out) / "profile_summary.csv"}')
    if a.plot:
        plot(rows, out)


if __name__ == '__main__':
    main()
