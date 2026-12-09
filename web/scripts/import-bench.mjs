#!/usr/bin/env node
// Convert a bench run's condition_summary.csv into NPU Lab CSV import files, split by PE.
// Each output file becomes one experiment (e.g. "BERT-base PE1") via the entry screen's CSV import.
//
// Usage:
//   node scripts/import-bench.mjs --run <bench-run-dir> --model "BERT-base" --input 128 \
//     [--out <dir>] [--slug bert-base]
//
//   --run    bench run directory containing condition_summary.csv
//            (config.json and cases/*/result.json are used when present)
//   --model  display name used in notes and suggested experiment titles
//   --input  input size recorded in the `input` column (e.g. 128 tokens for BERT,
//            224 px for ResNet-50 / ViT)
//   --out    output directory (default: <run>/site-import)
//   --slug   file-name prefix (default: model name, lowercased, non-alphanumerics → '-')
import {readFile, writeFile, mkdir} from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import {parseDelimited, importRows, validateRows} from '../public/src/validation.js';

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    if (!argv[i].startsWith('--')) throw new Error(`Unexpected argument: ${argv[i]}`);
    out[argv[i].slice(2)] = argv[++i];
  }
  for (const key of ['run', 'model', 'input']) if (!out[key]) throw new Error(`--${key} is required`);
  if (!Number.isInteger(Number(out.input)) || Number(out.input) <= 0) throw new Error('--input must be a positive integer');
  return out;
}
const median = xs => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};
const round = (x, digits) => Number(Number(x).toFixed(digits));
const quote = v => '"' + String(v ?? '').replaceAll('"', '""') + '"';
async function readJSON(file, fallback = null) {
  try { return JSON.parse(await readFile(file, 'utf8')); } catch { return fallback; }
}

// '통과' only when every trial's worker result says status ok and all output checks passed.
// Without cases/ data we record '미실시' instead of inventing a verification result.
async function validationStatus(run, benchModel, mode, batch, pe, trials) {
  let seen = 0;
  for (let trial = 1; trial <= trials; trial++) {
    const result = await readJSON(path.join(run, 'cases', `${benchModel}_${mode}_b${batch}_pe${pe}_t${trial}`, 'result.json'));
    if (!result) continue;
    seen++;
    const checks = Object.values(result.output_checks || {});
    if (result.status !== 'ok' || !checks.length || checks.some(c => !c.valid)) return '미실시';
  }
  return seen === trials ? '통과' : '미실시';
}

async function main() {
  const a = parseArgs(process.argv.slice(2));
  const run = path.resolve(a.run);
  const config = await readJSON(path.join(run, 'config.json'), {});
  const repeats = config.repeats ?? '';
  const outDir = path.resolve(a.out || path.join(run, 'site-import'));
  const slug = a.slug || a.model.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

  const matrix = parseDelimited(await readFile(path.join(run, 'condition_summary.csv'), 'utf8'));
  const headers = matrix.shift();
  const col = name => {
    const i = headers.indexOf(name);
    if (i < 0) throw new Error(`condition_summary.csv has no "${name}" column`);
    return i;
  };
  const conditions = matrix.map(cells => ({
    benchModel: cells[col('model')],
    mode: cells[col('mode')],
    batch: Number(cells[col('batch')]),
    pe: Number(cells[col('pe')]),
    trials: Number(cells[col('trials')]),
    latency: Number(cells[col('representative_ms')]),
    firstCalls: JSON.parse(cells[col('first_call_ms')]),
    min: Number(cells[col('pooled_min_ms')]),
    max: Number(cells[col('pooled_max_ms')]),
  }));

  const columns = ['mode', 'input', 'output', 'batch', 'repeats', 'latency', 'min', 'max',
    'throughput', 'setup', 'costScope', 'cacheState', 'statistic', 'recompiles', 'status', 'validation', 'note'];
  await mkdir(outDir, {recursive: true});
  const written = [];
  for (const pe of [...new Set(conditions.map(c => c.pe))].sort((x, y) => x - y)) {
    const rows = [];
    for (const c of conditions.filter(c => c.pe === pe).sort((x, y) => x.batch - y.batch || x.mode.localeCompare(y.mode))) {
      const note = `${a.model} PE${pe} · 웜업${config.warmup ?? '?'}·반복${repeats || '?'}×${c.trials}trial · ` +
        '대표값=trial 중앙값의 중앙값 · Min/Max=전체 trial 합산 · 초기 비용 C=첫 호출(컴파일 포함) trial 중앙값 · ' +
        '출력 검증=shape/NaN/라벨 sanity 체크';
      rows.push({
        mode: c.mode === 'compile' ? 'Compile' : 'Eager',
        input: Number(a.input),
        output: '', // encoder workload: no generated tokens
        batch: c.batch,
        repeats,
        latency: round(c.latency, 3),
        min: round(c.min, 3),
        max: round(c.max, 3),
        throughput: round(c.batch * 1000 / c.latency, 2), // samples/s
        setup: round(median(c.firstCalls), 1),
        costScope: '버킷별', // compile cost is per (input, batch) shape
        cacheState: c.mode === 'compile' ? 'cold' : '해당 없음',
        statistic: 'Median',
        recompiles: '',
        status: '성공',
        validation: await validationStatus(run, c.benchModel, c.mode, c.batch, pe, c.trials),
        note,
      });
    }
    const csv = '﻿' + [columns.join(','), ...rows.map(r => columns.map(k => quote(r[k])).join(','))].join('\r\n');
    const issues = validateRows(importRows(csv), 'encoder-classify');
    if (issues.errors.length) throw new Error(`Generated CSV failed site validation: ${issues.errors[0]}`);
    const file = path.join(outDir, `${slug}_pe${pe}.csv`);
    await writeFile(file, csv);
    written.push({file, pe, rows: rows.length});
  }

  console.log(`Converted ${conditions.length} conditions from ${run}`);
  for (const w of written) {
    console.log(`  ${w.file} (${w.rows} rows) → experiment "${a.model} PE${w.pe}"`);
  }
  console.log('\nSuggested experiment environment:');
  console.log(`  workload: encoder-classify · model: ${a.model} · input: ${a.input}`);
  console.log('  (create one experiment per PE, set the environment, then use CSV 가져오기 on the entry screen)');
}

main().catch(e => { console.error(e.message || e); process.exit(1); });
