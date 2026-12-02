"""Common benchmark runner: one fresh worker process + fresh compile cache per trial.

Fixed team protocol (decided 2026-12-02 from the warmup_check curves):
  warmup 10 fixed, repeats 500 fixed (no time-based stop), 3 independent trials,
  first call recorded as phase='first' and excluded from statistics,
  timer = common.timed_call (sync -> forward -> sync), H2D/D2H excluded,
  representative value = median over trials of the per-trial median.

Usage:
  python bench/runner.py --model bert --pes 1,2,4 --batches 1,4 \
      --modes eager,compile --trials 3 [--device furiosa:0] [--dry-run]

Each (model, mode, batch, pe, trial) runs in its own subprocess (bench/worker.py)
with a private empty cache directory; reuse of an existing cache raises.
--dry-run writes config.json/manifest.json and prints the plan without touching the NPU.
"""
import argparse
import random
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import now, write_json  # noqa: E402

WARMUP = 10
REPEATS = 500
DEFAULT_PES = [1, 2, 4]
DEFAULT_BATCHES = [1, 4]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='plugin name in bench/plugins (bert|vit|resnet)')
    p.add_argument('--pes', default=','.join(map(str, DEFAULT_PES)))
    p.add_argument('--batches', default=','.join(map(str, DEFAULT_BATCHES)))
    p.add_argument('--modes', default='eager,compile')
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--device', default='furiosa:0')
    p.add_argument('--warmup', type=int, default=WARMUP)
    p.add_argument('--repeats', type=int, default=REPEATS)
    p.add_argument('--out', type=Path, default=HERE / 'runs')
    p.add_argument('--bert-posid-int32', action=argparse.BooleanOptionalAction, default=True,
                   help='BERT only: pass explicit int32 position_ids (int64 buffer fails to '
                        'compile at fusion 2 eager; see BERT/vitstyle runs 20261124T065313Z)')
    p.add_argument('--seed', type=int, default=2026, help='trial-order shuffle seed')
    p.add_argument('--dry-run', action='store_true', help='write config/manifest, run nothing')
    return p.parse_args()


def main():
    a = parse_args()
    pes = [int(x) for x in a.pes.split(',')]
    batches = [int(x) for x in a.batches.split(',')]
    modes = a.modes.split(',')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(3)
    run = a.out / run_id
    run.mkdir(parents=True, exist_ok=False)

    cfg = dict(run_id=run_id, model=a.model, device=a.device, warmup=a.warmup, repeats=a.repeats,
               pes=pes, batches=batches, modes=modes, trials=a.trials,
               bert_posid_int32=a.bert_posid_int32, created_utc=now(),
               protocol='warmup10_repeat500_fresh_process_fresh_cache_3trials',
               representative='median_over_trials_of_trial_median')
    write_json(run / 'config.json', cfg)

    rng = random.Random(a.seed)
    workers = []
    for trial in range(1, a.trials + 1):
        conditions = [(mode, b, pe) for pe in pes for b in batches for mode in modes]
        rng.shuffle(conditions)   # independent condition order per trial
        for mode, b, pe in conditions:
            case = f'{a.model}_{mode}_b{b}_pe{pe}_t{trial}'
            workers.append(dict(case_id=case, model=a.model, mode=mode, batch=b, pe=pe,
                                trial=trial, cache_path=str(run / 'caches' / f'{case}_f{pe}')))
    write_json(run / 'manifest.json', dict(run_id=run_id, workers=workers, status='created'))

    print(f'BENCH_RUN {run}', flush=True)
    for w in workers:
        print(('PLAN ' if a.dry_run else 'START ') + w['case_id'], flush=True)
        if a.dry_run:
            continue
        rc = subprocess.run([sys.executable, str(HERE / 'worker.py'),
                             '--run', str(run), '--case', w['case_id']]).returncode
        print(f'END {w["case_id"]} rc={rc}', flush=True)
    manifest = dict(run_id=run_id, workers=workers,
                    status='dry_run' if a.dry_run else 'finished', ended_utc=now())
    write_json(run / 'manifest.json', manifest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
