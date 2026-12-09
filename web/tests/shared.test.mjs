import test,{before,after} from 'node:test';
import assert from 'node:assert/strict';
import {createTestDatabase} from './support/database.mjs';
import {createHandler,isEditor,sessionToken,validateChanges,createSupabase} from '../netlify/lib/service.mjs';
import {SharedRepository,changeSet} from '../public/src/shared-storage.js';
import {makeExperiment,emptyDatabase,emptyRow} from '../public/src/data.js';

let db,env,rpc,migration,handler;
before(async()=>{({db,env,rpc,migration}=await createTestDatabase());handler=createHandler({env,rpc});});
after(async()=>{await db.close();});
function request(path,{method='GET',body,cookie,origin='https://npu.test'}={}){
  return new Request(`https://npu.test/api/${path}`,{method,headers:{...(method==='GET'?{}:{origin}),
    ...(cookie?{cookie}:{}),...(body===undefined?{}:{'Content-Type':'application/json'})},
    ...(body===undefined?{}:{body:JSON.stringify(body)})});
}
function client(){
  let cookie='';
  const fetcher=async(path,options={})=>{
    const response=await handler(new Request('https://npu.test'+path,{...options,
      headers:{...options.headers,...(options.method!=='GET'?{origin:'https://npu.test'}:{}),...(cookie?{cookie}:{})}}));
    if(response.headers.has('set-cookie'))cookie=response.headers.get('set-cookie').split(';')[0];
    return response;
  };
  return new SharedRepository(fetcher);
}
test('visitor cannot mutate, incorrect code rejected, cross-origin rejected',async()=>{
  assert.equal((await handler(request('changes',{method:'POST',body:{changes:[]}}))).status,401);
  assert.equal((await handler(request('session',{method:'POST',body:{code:'wrong'}}))).status,401);
  assert.equal((await handler(request('session',{method:'POST',body:{code:env.TEAM_EDIT_KEY},origin:'https://other.test'}))).status,403);
  const login=await handler(request('session',{method:'POST',body:{code:env.TEAM_EDIT_KEY}}));
  assert.equal(login.status,200);assert.match(login.headers.get('set-cookie'),/HttpOnly; SameSite=Strict/);
  assert.match(login.headers.get('set-cookie'),/Secure/);assert.equal(login.headers.get('cache-control'),'no-store');
  assert.doesNotMatch(await login.text(),new RegExp(env.TEAM_EDIT_KEY));
});
test('cookie expires, cannot be forged, and key rotation invalidates it',()=>{
  const now=Date.now(),token=sessionToken(env.TEAM_EDIT_KEY,now);
  const req=request('workspace',{cookie:`__Host-npu_editor=${token}`});
  assert.equal(isEditor(req,env,now),true);
  assert.equal(isEditor(req,env,now+8*60*60*1000),false);
  assert.equal(isEditor(req,{...env,TEAM_EDIT_KEY:'a-new-strong-team-edit-key'},now),false);
  assert.equal(isEditor(request('workspace',{cookie:`__Host-npu_editor=${token}corrupted`}),env,now),false);
});
test('two editors share records, private records stay hidden, publish and archive are reflected',async()=>{
  const one=client(),two=client(),visitor=client();
  let d1=await one.unlock(env.TEAM_EDIT_KEY);await two.unlock(env.TEAM_EDIT_KEY);
  const e=makeExperiment();e.title='공동 기록';e.author='팀원 1';e.rows=[emptyRow()];
  d1.experiments.push(e);d1=await one.save(d1);
  assert.equal(d1.experiments.find(x=>x.id===e.id).version,1);
  assert.equal((await two.load()).experiments.find(x=>x.id===e.id).author,'팀원 1');
  assert.equal((await visitor.load()).experiments.some(x=>x.id===e.id),false);
  d1.experiments.find(x=>x.id===e.id).published=true;d1=await one.save(d1);
  assert.equal((await visitor.load()).experiments.some(x=>x.id===e.id),true);
  d1.experiments.find(x=>x.id===e.id).archived=true;d1=await one.save(d1);
  assert.equal((await visitor.load()).experiments.some(x=>x.id===e.id),false);
  assert.equal((await two.load()).experiments.find(x=>x.id===e.id).rows.length,1);
  d1.experiments.find(x=>x.id===e.id).archived=false;await one.save(d1);
  assert.equal((await visitor.load()).experiments.some(x=>x.id===e.id),true);
  await one.lock();assert.equal(one.editor,false);
  await assert.rejects(()=>one.save(d1),/편집/);
});
test('stale updates fail atomically and preserve unsaved local values',async()=>{
  const one=client(),two=client();
  let d1=await one.unlock(env.TEAM_EDIT_KEY),d2=await two.unlock(env.TEAM_EDIT_KEY);
  const id=d1.experiments[0].id;
  d1.experiments.find(x=>x.id===id).title='먼저 저장';await one.save(d1);
  d2.experiments.find(x=>x.id===id).title='미저장 수정';
  const extra=makeExperiment();extra.title='충돌과 함께 롤백';d2.experiments.push(extra);
  await assert.rejects(()=>two.save(d2),e=>e.code==='conflict');
  assert.equal(d2.experiments.find(x=>x.id===id).title,'미저장 수정');
  const stored=await one.load();assert.equal(stored.experiments.find(x=>x.id===id).title,'먼저 저장');
  assert.equal(stored.experiments.some(x=>x.id===extra.id),false);
});
test('adding another experiment never overwrites stale unchanged records',async()=>{
  const one=client(),two=client();let d1=await one.unlock(env.TEAM_EDIT_KEY),d2=await two.unlock(env.TEAM_EDIT_KEY);
  const id=d1.experiments[0].id;d1.experiments[0].purpose='최신 목적';await one.save(d1);
  const extra=makeExperiment();extra.title='다른 실험';d2.experiments.push(extra);const saved=await two.save(d2);
  assert.equal(saved.experiments.find(x=>x.id===id).purpose,'최신 목적');
  assert.ok(saved.experiments.find(x=>x.id===extra.id));
});
test('preset changes use revision checks and public visitors cannot read team presets',async()=>{
  const one=client(),two=client(),visitor=client();let d1=await one.unlock(env.TEAM_EDIT_KEY),d2=await two.unlock(env.TEAM_EDIT_KEY);
  d1.presets.model=['팀 내부 후보'];await one.save(d1);d2.presets.model=['동시 수정'];
  await assert.rejects(()=>two.save(d2),e=>e.code==='conflict');
  assert.deepEqual((await visitor.load()).presets.model,[]);
});
test('backup import appends fresh private IDs and never replaces shared records',async()=>{
  const c=client(),before=await c.unlock(env.TEAM_EDIT_KEY);
  const backup={...emptyDatabase(),experiments:[{...before.experiments[0],published:true}]};
  const after=await c.restore(JSON.stringify(backup));
  assert.equal(after.experiments.length,before.experiments.length+1);
  const imported=after.experiments.find(e=>!before.experiments.some(old=>old.id===e.id));
  assert.equal(imported.published,false);assert.equal(imported.archived,false);
  assert.ok(after.experiments.find(e=>e.id===backup.experiments[0].id));
});
test('server validates numbers, duplicate rows, IDs and field lengths',()=>{
  const e=makeExperiment();e.rows=[{...emptyRow(),input:128,batch:1,latency:-1}];
  const body={changes:[{id:e.id,expectedVersion:0,experiment:e}]};
  assert.throws(()=>validateChanges(body),/0 이상/);
  e.rows=[{...emptyRow(),input:128,batch:1},{...emptyRow(),input:128,batch:1}];
  assert.throws(()=>validateChanges(body),/중복/);
  e.rows=[];e.title='x'.repeat(201);assert.throws(()=>validateChanges(body),/길이/);
  assert.throws(()=>validateChanges({changes:[{id:'not-uuid',expectedVersion:0,experiment:e}]}),/ID/);
  assert.throws(()=>validateChanges({changes:[],presets:{model:[],npu:[],sdk:[]}}),/버전/);
});
test('deltas ignore object key order and convert removal to archive',()=>{
  const e={...makeExperiment(),version:3},before={...emptyDatabase(),experiments:[e]};
  const next=structuredClone(before);next.experiments[0].environment=Object.fromEntries(Object.entries(e.environment).reverse());
  assert.equal(changeSet(before,next).changes.length,0);
  next.experiments=[];const changes=changeSet(before,next).changes;
  assert.equal(changes[0].expectedVersion,3);assert.equal(changes[0].experiment.archived,true);
});
test('anonymous and authenticated clients cannot bypass API through SQL tables or RPC',async()=>{
  for(const role of ['anon','authenticated']){
    await db.exec(`set role ${role}`);
    try{
      await assert.rejects(db.query('select * from public.npu_experiments'),/permission denied/);
      await assert.rejects(db.query('select public.npu_read_workspace(true)'),/permission denied/);
      await assert.rejects(db.query("select public.npu_apply_changes('[]'::jsonb)"),/permission denied/);
    }finally{await db.exec('reset role');}
  }
});
test('migration is rerunnable without data loss and service role can use it',async()=>{
  const before=(await rpc('npu_read_workspace',{p_editor:true})).experiments.length;
  await db.exec(migration);await db.exec('set role service_role');
  try{assert.equal((await rpc('npu_read_workspace',{p_editor:true})).experiments.length,before);}
  finally{await db.exec('reset role');}
});
test('DB failures are sanitized and missing SQL has a useful setup error',async()=>{
  const call=createSupabase(env,async()=>Response.json({code:'PGRST202',message:'private raw details'},{status:404}));
  await assert.rejects(()=>call('npu_read_workspace',{}),e=>e.code==='database_not_ready'&&!e.message.includes('private raw'));
  const missing=createHandler({env:{},rpc});assert.equal((await missing(request('health'))).status,503);
  const response=await handler(request('health'));assert.equal(response.status,200);assert.equal((await response.json()).database,'ready');
});
