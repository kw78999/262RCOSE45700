import {createHash, createHmac, timingSafeEqual} from 'node:crypto';
import {validateDatabase} from '../../public/src/validation.js';
import {emptyDatabase} from '../../public/src/data.js';

const MAX_BYTES = 2 * 1024 * 1024;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SESSION_SECONDS = 8 * 60 * 60;
const plain = x => x && typeof x === 'object' && !Array.isArray(x);
export class ApiError extends Error {
  constructor(status, message, code='request_failed') { super(message);this.status=status;this.code=code; }
}
const fail = (status,message,code) => { throw new ApiError(status,message,code); };
const safeEqual = (a,b) => timingSafeEqual(createHash('sha256').update(a).digest(),createHash('sha256').update(b).digest());
function signingKey(env) {
  const key=env.TEAM_EDIT_KEY;
  if(typeof key!=='string'||key.length<16) fail(503,'Netlify의 TEAM_EDIT_KEY를 16자 이상의 편집 코드로 설정하세요.','configuration_missing');
  return key;
}
export function sessionToken(key, now=Date.now()) {
  const body=Buffer.from(JSON.stringify({exp:Math.floor(now/1000)+SESSION_SECONDS,role:'team-editor'})).toString('base64url');
  return `${body}.${createHmac('sha256',key).update(body).digest('base64url')}`;
}
function cookieName(request) { return new URL(request.url).protocol==='https:'?'__Host-npu_editor':'npu_editor'; }
export function isEditor(request,env,now=Date.now()) {
  try {
    const name=cookieName(request)+'=';
    const raw=(request.headers.get('cookie')||'').split(';').map(x=>x.trim()).find(x=>x.startsWith(name))?.slice(name.length);
    if(!raw||raw.length>1024) return false;
    const [body,signature,extra]=raw.split('.');
    if(!body||!signature||extra) return false;
    if(!safeEqual(signature,createHmac('sha256',signingKey(env)).update(body).digest('base64url'))) return false;
    const data=JSON.parse(Buffer.from(body,'base64url').toString());
    return data.role==='team-editor'&&Number.isSafeInteger(data.exp)&&data.exp>Math.floor(now/1000);
  } catch { return false; }
}
function sessionCookie(request,token,maxAge=SESSION_SECONDS) {
  return `${cookieName(request)}=${token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=${maxAge}${new URL(request.url).protocol==='https:'?'; Secure':''}`;
}
function sameOrigin(request) {
  if(request.headers.get('origin')!==new URL(request.url).origin) fail(403,'현재 사이트에서 요청을 다시 보내세요.','origin_rejected');
}
async function jsonBody(request) {
  if(!request.headers.get('content-type')?.toLowerCase().startsWith('application/json')) fail(415,'JSON 형식으로 요청하세요.');
  if(Number(request.headers.get('content-length'))>MAX_BYTES) fail(413,'한 번에 저장할 데이터는 2MB 이하로 나누어 주세요.');
  if(!request.body) fail(400,'요청 데이터가 없습니다.');
  const reader=request.body.getReader(),parts=[];let size=0;
  while(true) {
    const {done,value}=await reader.read();if(done) break;
    size+=value.byteLength;
    if(size>MAX_BYTES){await reader.cancel();fail(413,'한 번에 저장할 데이터는 2MB 이하로 나누어 주세요.');}
    parts.push(Buffer.from(value));
  }
  try{return JSON.parse(Buffer.concat(parts).toString('utf8'));}
  catch{fail(400,'JSON 형식을 확인하세요.');}
}
function text(value,label,max,{optional=false}={}) {
  if(value===undefined&&optional)return '';
  if(typeof value!=='string'||value.length>max)fail(400,`${label} 형식 또는 길이를 확인하세요.`);
  return value;
}
function experimentInput(e,id) {
  if(!plain(e))fail(400,'실험 정보를 확인하세요.');
  if(e.id!==undefined&&e.id!==id)fail(400,'실험 ID가 일치하지 않습니다.');
  const title=text(e.title,'실험명',200).trim();if(!title)fail(400,'실험명은 필수입니다.');
  if(!plain(e.environment)||Object.keys(e.environment).length>30)fail(400,'환경 정보를 확인하세요.');
  for(const [k,v] of Object.entries(e.environment)) {text(k,'환경 항목',80);text(v,'환경 값',4000);}
  if(!Array.isArray(e.rows)||e.rows.length>1000)fail(400,'실험당 결과는 1,000행 이하로 등록하세요.');
  for(const row of e.rows) {
    if(!plain(row)||Object.keys(row).length>60)fail(400,'측정 행 형식을 확인하세요.');
    for(const [k,v] of Object.entries(row)) {
      text(k,'측정 항목',80);
      if(typeof v==='string')text(v,'측정 값',4000);
      else if(typeof v!=='number'||!Number.isFinite(v))fail(400,'측정 값은 문자열 또는 유한한 숫자여야 합니다.');
    }
  }
  for(const key of ['published','archived'])if(e[key]!==undefined&&typeof e[key]!=='boolean')fail(400,'공개·보관 상태를 확인하세요.');
  return {id,title,purpose:text(e.purpose,'목적',6000,{optional:true}),environment:e.environment,
    author:text(e.author,'작성자 표시',80,{optional:true}),published:e.published??false,archived:e.archived??false,rows:e.rows};
}
export function validateChanges(body) {
  if(!plain(body)||!Array.isArray(body.changes)||body.changes.length>100)fail(400,'한 번에 최대 100개 실험을 저장할 수 있습니다.');
  const ids=new Set();
  const changes=body.changes.map(c=>{
    if(!plain(c)||!UUID.test(c.id)||ids.has(c.id))fail(400,'실험 ID가 잘못되었거나 중복됩니다.');
    ids.add(c.id);
    if(!Number.isSafeInteger(c.expectedVersion)||c.expectedVersion<0)fail(400,'실험 수정 버전이 필요합니다.');
    return {id:c.id,expectedVersion:c.expectedVersion,experiment:experimentInput(c.experiment,c.id)};
  });
  let presets=null,presetsVersion=null;
  if(body.presets!==undefined&&body.presets!==null){
    if(!plain(body.presets)||!Number.isSafeInteger(body.presetsVersion)||body.presetsVersion<1)fail(400,'프리셋 수정 버전이 필요합니다.');
    presets={};
    for(const k of ['model','npu','sdk']){
      if(!Array.isArray(body.presets[k])||body.presets[k].length>100)fail(400,'프리셋은 종류별 100개 이하로 입력하세요.');
      presets[k]=body.presets[k].map(v=>text(v,'프리셋 값',300));
    }
    presetsVersion=body.presetsVersion;
  }
  try{validateDatabase({...emptyDatabase(),presets:presets??emptyDatabase().presets,experiments:changes.map(c=>c.experiment)});}
  catch(e){fail(400,e.message,'validation_failed');}
  return {p_changes:changes,p_presets:presets,p_presets_version:presetsVersion};
}
export function createSupabase(env, fetchImpl=fetch) {
  return async (name,args)=>{
    let base;
    try {base=new URL(env.SUPABASE_URL);if(base.protocol!=='https:'||base.username||base.password)throw Error();}
    catch{fail(503,'Netlify의 SUPABASE_URL에 프로젝트 HTTPS API 주소를 설정하세요.','configuration_missing');}
    if(!env.SUPABASE_SECRET_KEY)fail(503,'Netlify의 SUPABASE_SECRET_KEY를 설정하세요.','configuration_missing');
    let response;
    try{response=await fetchImpl(`${base.origin}/rest/v1/rpc/${name}`,{
      method:'POST',headers:{apikey:env.SUPABASE_SECRET_KEY,'Content-Type':'application/json'},
      body:JSON.stringify(args),signal:AbortSignal.timeout(20000)
    });}catch{fail(502,'DB에 연결하지 못했습니다. 잠시 후 최신 결과를 확인하세요.','database_unavailable');}
    const result=await response.json().catch(()=>null);
    if(!response.ok){
      if(result?.message?.includes('LAB_CONFLICT')||['23505','40001','40P01'].includes(result?.code))
        fail(409,'다른 팀원이 먼저 수정했습니다. 입력은 유지됩니다. JSON 백업 후 최신 결과를 불러와 변경 내용을 다시 적용하세요.','conflict');
      if(['PGRST202','42P01','42883'].includes(result?.code))
        fail(503,'Supabase SQL Editor에서 supabase/001_shared_workspace.sql을 먼저 실행하세요.','database_not_ready');
      if(response.status===401||response.status===403)
        fail(503,'Supabase 서버 키와 SQL 접근 권한을 확인하세요.','database_access_failed');
      fail(502,'DB 요청을 완료하지 못했습니다. 입력은 유지됩니다. 최신 결과를 확인한 후 다시 시도하세요.','database_failed');
    }
    if(!result||result.schemaVersion!==2||!Array.isArray(result.experiments))fail(502,'DB 응답 형식이 올바르지 않습니다.','database_schema_mismatch');
    return result;
  };
}
export function createHandler({env=process.env,rpc,now=Date.now}={}) {
  const call=rpc??createSupabase(env);
  return async request=>{
    const headers={'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','Netlify-CDN-Cache-Control':'no-store','X-Content-Type-Options':'nosniff'};
    const send=(data,status=200,extra={})=>new Response(JSON.stringify(data),{status,headers:{...headers,...extra}});
    try{
      const path=new URL(request.url).pathname.replace(/^\/(?:api|\.netlify\/functions\/api)/,'').replace(/\/$/,'')||'/';
      const method=request.method,editor=isEditor(request,env,now());
      if(!['GET','POST','DELETE'].includes(method))fail(405,'지원하지 않는 요청입니다.');
      if(method!=='GET')sameOrigin(request);
      if(path==='/session'){
        if(method==='GET')return send({editor});
        if(method==='DELETE')return send({editor:false},200,{'Set-Cookie':sessionCookie(request,'',0)});
        const key=signingKey(env),body=await jsonBody(request);
        if(!plain(body)||typeof body.code!=='string'||body.code.length>256||!safeEqual(body.code,key))fail(401,'편집 코드가 올바르지 않습니다.','invalid_edit_code');
        return send({editor:true},200,{'Set-Cookie':sessionCookie(request,sessionToken(key,now()))});
      }
      if(path==='/health'&&method==='GET'){
        signingKey(env);await call('npu_read_workspace',{p_editor:false});
        return send({ok:true,database:'ready',schemaVersion:2});
      }
      if(path==='/workspace'&&method==='GET')return send(await call('npu_read_workspace',{p_editor:editor}));
      if(path==='/changes'&&method==='POST'){
        if(!editor)fail(401,'팀 편집 모드가 필요합니다. 편집 코드를 다시 입력하세요.','editor_required');
        return send(await call('npu_apply_changes',validateChanges(await jsonBody(request))));
      }
      fail(404,'요청한 API가 없습니다.','not_found');
    }catch(e){
      return send({error:e instanceof ApiError?e.message:'서버 요청을 처리하지 못했습니다.',code:e instanceof ApiError?e.code:'internal_error'},e instanceof ApiError?e.status:500);
    }
  };
}
