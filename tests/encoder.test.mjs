import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyRow,makeExperiment,emptyDatabase,demoDatabase,hiddenEnvKeys,envFields} from '../public/src/data.js';
import {workloadOf,inScope,pairs,value,speedup,breakEven,recommend,fmt} from '../public/src/analysis.js';
import {validateRows,importRows,toCSV,validateDatabase} from '../public/src/validation.js';
import {validateChanges} from '../netlify/lib/service.mjs';
import {comparisonChart} from '../public/src/charts.js';

// Encoder rows carry no generated tokens: output stays blank.
const encRow=(mode='Eager',o={})=>({...emptyRow(mode),output:'',input:128,batch:1,repeats:500,
  latency:18.471,min:16.951,max:20.248,throughput:54.14,setup:41161,
  costScope:'버킷별',validation:'통과',...o});
// Measured BERT-base PE1 b1 values from the 2026-12-02 bench run.
const bertCompile=o=>encRow('Compile',{latency:2.035,min:1.994,max:2.214,throughput:491.46,setup:142980.7,...o});
function encoderExperiment(eager={},compile={}){
  const e=makeExperiment();
  e.environment.workload='encoder-classify';
  e.environment.cachePolicy='unconfirmed'; // KV-cache premise must not matter here
  e.rows=[encRow('Eager',eager),bertCompile(compile)];
  return e;
}

test('workload defaults to llm-generate and only encoder-classify switches rules',()=>{
  assert.equal(workloadOf(makeExperiment()),'llm-generate');
  assert.equal(workloadOf({environment:{}}),'llm-generate');
  assert.equal(workloadOf(encoderExperiment()),'encoder-classify');
});
test('encoder scope ignores output tokens but still requires Median',()=>{
  assert.equal(inScope(encRow()),false); // llm rules still exclude blank output
  assert.equal(inScope(encRow(),'encoder-classify'),true);
  assert.equal(inScope(encRow('Eager',{statistic:'Mean (이전 기록)'}),'encoder-classify'),false);
  assert.equal(inScope({...encRow(),output:256}),true); // llm behaviour unchanged
});
test('encoder pairs group by input and batch without output',()=>{
  const ps=pairs([encRow(),bertCompile(),encRow('Eager',{batch:4})],'encoder-classify');
  assert.equal(ps.length,2);
  assert.equal(ps[0].output,null);
  assert.equal(ps[0].Compile.mode,'Compile');
  assert.equal(value(ps[0].Eager,'latency','encoder-classify'),18.471);
  assert.equal(Number(speedup(ps[0],'encoder-classify').toFixed(2)),9.08);
});
test('encoder recommendation skips KV-cache and 256-token guards and matches the report break-even',()=>{
  const e=encoderExperiment();
  const r=recommend(e,{batch:1,input:128,count:10000});
  assert.equal(r.kind,'ready');
  assert.equal(r.mode,'Compile');
  // (142980.7 - 41161) / (18.471 - 2.035) = 6194.7 → boundary 6195 (report: ~6,200 calls)
  assert.equal(r.breakEven.n,6195);
  assert.equal(recommend(e,{batch:1,input:128,count:6194}).mode,'Eager');
  assert.equal(recommend(e,{batch:1,input:128,count:6195}).mode,'Compile');
});
test('encoder recommendation still demands verified outputs, cold cost and no recompiles',()=>{
  const query={batch:1,input:128,count:100};
  for(const bad of [{validation:'미실시'},{validation:'실패'},{cacheState:'미확인'},{costScope:'미확인'},{recompiles:2},{setup:''}])
    assert.equal(recommend(encoderExperiment({},bad),query).kind,'hold');
  assert.equal(recommend(encoderExperiment(),{...query,batch:64}).kind,'hold'); // unmeasured condition
});
test('encoder validation drops the 256-token warning but keeps Median and duplicate rules',()=>{
  const rows=[encRow(),bertCompile()];
  const issues=validateRows(rows,'encoder-classify');
  assert.equal(issues.errors.length,0);
  assert.equal(issues.warnings.length,0);
  assert.ok(validateRows(rows,'llm-generate').warnings.length); // same rows stay legacy under llm rules
  assert.ok(validateRows([encRow(),encRow()],'encoder-classify').errors.some(x=>x.includes('중복')));
  assert.ok(validateRows([encRow('Eager',{statistic:'Mean (이전 기록)'})],'encoder-classify').warnings.length);
});
test('encoder CSV import round trip stays valid',()=>{
  const imported=importRows(toCSV([encRow(),bertCompile()]));
  assert.equal(imported[0].output,'');
  assert.equal(validateRows(imported,'encoder-classify').errors.length,0);
  assert.equal(inScope(imported[0],'encoder-classify'),true);
});
test('fmt keeps ~3 significant digits by default and respects explicit digits',()=>{
  assert.equal(fmt(2.035),'2.04');
  assert.equal(fmt(18.471),'18.5');
  assert.equal(fmt(88.24),'88.2');
  assert.equal(fmt(491.46),'491');
  assert.equal(fmt(142980.7),'142,981');
  assert.equal(fmt(0.123),'0.123');
  assert.equal(fmt(0),'0');
  assert.equal(fmt(''),'—');
  assert.equal(fmt(2.035,0),'2'); // explicit digits unchanged
  assert.equal(fmt(101.637,1),'101.6');
  assert.equal(fmt(6194.7,3),'6,194.7');
});
test('comparison chart draws encoder bars with a data-driven axis',()=>{
  const ps=pairs([encRow(),bertCompile(),
    encRow('Eager',{batch:64,latency:88.24,min:88.11,max:88.38,setup:157400}),
    bertCompile({batch:64,latency:74.23,min:74.1,max:74.26,setup:448610})],'encoder-classify');
  const svg=comparisonChart(ps,'latency','ms','bar','encoder-classify');
  const bars=(svg.match(/<rect /g)||[]).length-1; // minus the hatch-pattern rect
  assert.equal(bars,4); // 2 conditions × Eager/Compile
  assert.ok(svg.includes('18.5')&&svg.includes('88.2'),'value labels show measured latencies');
  assert.match(svg,/101[.,]6/); // axis max tracks the data (88.38 × 1.15), not the 1.15 fallback
  assert.ok(!svg.includes('NaN'));
  const tp=comparisonChart(ps,'throughput','samples/s','bar','encoder-classify');
  assert.equal((tp.match(/<rect /g)||[]).length-1,4);
});
test('encoder chart with a single input size labels the axis by batch only',()=>{
  const ps=pairs([encRow(),bertCompile(),
    encRow('Eager',{batch:64,latency:88.24,min:88.11,max:88.38}),
    bertCompile({batch:64,latency:74.23,min:74.1,max:74.26})],'encoder-classify');
  const svg=comparisonChart(ps,'latency','ms','bar','encoder-classify');
  assert.ok(svg.includes('배치 1')&&svg.includes('배치 64'),'batch labels are the primary ticks');
  assert.ok(!/>128</.test(svg),'the single input size is not repeated under every bar');
  assert.ok(svg.includes('배치 크기'),'aria label describes the batch axis');
  const mixed=pairs([encRow(),bertCompile(),
    encRow('Eager',{input:256,latency:30,min:29,max:31}),
    bertCompile({input:256,latency:4,min:3.9,max:4.1})],'encoder-classify');
  const svg2=comparisonChart(mixed,'latency','ms','bar','encoder-classify');
  assert.ok(/>128</.test(svg2)&&/>256</.test(svg2),'multiple input sizes keep the input axis');
  assert.ok(svg2.includes('입력 토큰 수'));
});
test('comparison chart still draws LLM demo bars (regression)',()=>{
  const e=demoDatabase().experiments[0];
  const ps=pairs(e.rows.filter(r=>inScope(r))).filter(p=>p.batch===1);
  const svg=comparisonChart(ps,'latency','ms','bar');
  assert.equal((svg.match(/<rect /g)||[]).length-1,ps.length*2);
  assert.ok(!svg.includes('NaN'));
});
test('KV cache environment fields are hidden only for encoder workloads',()=>{
  assert.deepEqual(hiddenEnvKeys('encoder-classify'),['cachePolicy','cache']);
  assert.deepEqual(hiddenEnvKeys('llm-generate'),[]); // LLM edit form keeps every field
  assert.deepEqual(hiddenEnvKeys(undefined),[]);
  const keys=envFields.map(([k])=>k);
  for(const k of hiddenEnvKeys('encoder-classify'))assert.ok(keys.includes(k),`${k} exists in envFields`);
});
test('backups accept encoder experiments and reject unknown workload values',()=>{
  const d=emptyDatabase(),e=encoderExperiment();
  d.experiments.push(e);
  assert.equal(validateDatabase(d),d);
  const bad=structuredClone(d);
  bad.experiments[0].environment.workload='encoder';
  assert.throws(()=>validateDatabase(bad),/워크로드/);
});
test('shared save path accepts an encoder experiment payload',()=>{
  const e=encoderExperiment();
  const body={changes:[{id:'11111111-2222-4333-8444-555555555555',expectedVersion:0,
    experiment:{title:'BERT-base PE1',purpose:'',author:'suuin',environment:e.environment,rows:e.rows}}]};
  const out=validateChanges(structuredClone(body));
  assert.equal(out.p_changes[0].experiment.rows.length,2);
  body.changes[0].experiment.environment={...e.environment,workload:'typo'};
  assert.throws(()=>validateChanges(body),/워크로드/);
});
