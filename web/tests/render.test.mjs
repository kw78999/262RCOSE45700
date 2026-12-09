import test from 'node:test';
import assert from 'node:assert/strict';
import {demoDatabase,emptyDatabase} from '../public/src/data.js';

// Runs the real app.js against a minimal DOM stub and returns the rendered page HTML.
let loads=0;
async function openPage(page,workload,{annotations=false}={}){
  const listeners={};
  const element=()=>({innerHTML:'',textContent:'',dataset:{},classList:{add(){},remove(){}},
    addEventListener(){},querySelector:()=>null,querySelectorAll:()=>[]});
  const app={...element(),addEventListener:(type,fn)=>{listeners[type]=fn;}};
  const nodes={'#app':app,'#dialog':element(),'#toast':element()};
  const e=demoDatabase().experiments[0];
  e.environment.workload=workload;
  const workspace={...emptyDatabase(),presetsVersion:1,experiments:[{...e,version:1,published:true,archived:false}]};
  const stubs={document:{querySelector:s=>nodes[s]??null},location:{hash:'#'+page},
    window:{addEventListener(){},scrollTo(){}},localStorage:{getItem:()=>'real',setItem(){}},
    fetch:async url=>Response.json(String(url).endsWith('session')?{editor:false}:workspace)};
  const saved=Object.keys(stubs).map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)]);
  for(const [k,value] of Object.entries(stubs))Object.defineProperty(globalThis,k,{value,configurable:true,writable:true});
  try{
    await import(`../public/src/app.js?load=${++loads}`);
    for(let i=0;i<100&&!app.innerHTML.includes('app-shell');i++)await new Promise(r=>setTimeout(r,5));
    assert.ok(app.innerHTML.includes('app-shell'),'app rendered');
    if(annotations)await listeners.click({target:{closest:()=>({dataset:{action:'annotations'}})}});
    return app.innerHTML;
  }finally{
    for(const [k,d] of saved)if(d)Object.defineProperty(globalThis,k,d);else delete globalThis[k];
  }
}
const headers=html=>[...html.matchAll(/<th>(.*?)<\/th>/g)].map(m=>m[1]);

test('encoder entry table hides generation columns and uses samples/s',async()=>{
  const html=await openPage('entry','encoder-classify'),labels=headers(html);
  assert.ok(labels.includes('처리량 Median samples/s'));
  assert.ok(labels.includes('입력 크기'));
  assert.ok(!labels.some(l=>/prefill|decode|token/i.test(l)),labels.join(', '));
  for(const key of ['prefill','decode','actualOutput'])assert.ok(!html.includes(`data-field="${key}"`),key);
  assert.ok(html.includes('data-field="throughput"'));
});
test('LLM entry table keeps every generation column',async()=>{
  const labels=headers(await openPage('entry','llm-generate'));
  for(const l of ['입력 tokens','처리량 Median tokens/s','Prefill Median ms','Decode Median ms/token','실제 생성 tokens','Decode 재컴파일'])
    assert.ok(labels.includes(l),l);
});
const annotation=html=>html.match(/<div class="annotation">(.*?)<\/div>/)?.[1]??'';
test('design notes drop LLM-only premises for encoder experiments on every page',async()=>{
  for(const page of ['experiments','entry','dashboard','detail','recommend']){
    const note=annotation(await openPage(page,'encoder-classify',{annotations:true}));
    assert.ok(note.includes('화면 설계 주석'),page);
    assert.ok(!/KV cache|입력 길이|구간별/.test(note),`${page}: ${note}`);
  }
});
test('design notes keep the KV cache premise for LLM experiments',async()=>{
  assert.ok(annotation(await openPage('experiments','llm-generate',{annotations:true})).includes('고정 KV cache 전제'));
});
