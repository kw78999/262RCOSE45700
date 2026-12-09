import {emptyDatabase,uid} from './data.js';
import {validateDatabase} from './validation.js';

function canonical(value){
  if(Array.isArray(value))return value.map(canonical);
  if(value&&typeof value==='object')return Object.fromEntries(Object.keys(value).sort().map(k=>[k,canonical(value[k])]));
  return value;
}
const same=(a,b)=>JSON.stringify(canonical(a))===JSON.stringify(canonical(b));
export function editable(e){return {id:e.id,title:e.title,purpose:e.purpose||'',environment:e.environment,
  author:e.author||'',published:e.published===true,archived:e.archived===true,rows:e.rows};}
export function changeSet(before,after){
  validateDatabase(after);
  const previous=new Map(before.experiments.map(e=>[e.id,e]));
  const changes=[];
  for(const e of after.experiments){
    const old=previous.get(e.id);
    if(!old||!same(editable(old),editable(e)))changes.push({id:e.id,expectedVersion:old?.version||0,experiment:editable(e)});
    previous.delete(e.id);
  }
  // Old UI removals are translated into archive operations, never hard deletes.
  for(const e of previous.values())if(!e.archived)changes.push({id:e.id,expectedVersion:e.version,experiment:{...editable(e),archived:true,published:false}});
  const result={changes};
  if(!same(before.presets,after.presets)){result.presets=after.presets;result.presetsVersion=before.presetsVersion;}
  return result;
}
export class SharedRepository {
  editor=false;
  snapshot=null;
  busy=false;
  constructor(fetcher=(...args)=>fetch(...args)){this.fetcher=fetcher;}
  async request(path,{method='GET',body}={}){
    let response;
    try{response=await this.fetcher(`/api/${path}`,{method,credentials:'same-origin',cache:'no-store',
      ...(body===undefined?{}:{headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})});}
    catch{throw Error('서버에 연결하지 못했습니다. 입력은 유지됩니다. 네트워크를 확인하세요.');}
    let data;
    try{data=await response.json();}catch{throw Error('API가 아직 배포되지 않았습니다. Netlify 배포 상태를 확인하세요.');}
    if(!response.ok){if(response.status===401)this.editor=false;const error=Error(data.error||'요청에 실패했습니다.');error.code=data.code;throw error;}
    return data;
  }
  accept(data){validateDatabase(data);this.snapshot=structuredClone(data);return structuredClone(data);}
  async load(){const session=await this.request('session');this.editor=session.editor;return this.accept(await this.request('workspace'));}
  async unlock(code){await this.request('session',{method:'POST',body:{code}});this.editor=true;return this.load();}
  async lock(){await this.request('session',{method:'DELETE'});this.editor=false;this.snapshot=null;return this.load();}
  async save(next){
    if(!this.editor)throw Error('팀 편집 모드에서 저장할 수 있습니다.');
    if(!this.snapshot)throw Error('먼저 최신 결과를 불러오세요.');
    if(this.busy)throw Error('저장이 진행 중입니다. 완료될 때까지 기다려 주세요.');
    const changes=changeSet(this.snapshot,next);
    if(!changes.changes.length&&!changes.presets)return structuredClone(this.snapshot);
    this.busy=true;
    try{return this.accept(await this.request('changes',{method:'POST',body:changes}));}
    finally{this.busy=false;}
  }
  async export(data){return JSON.stringify(data,null,2);}
  async restore(text){
    const imported=validateDatabase(JSON.parse(text)),next=structuredClone(this.snapshot??emptyDatabase());
    // Import is append-only with fresh IDs. Existing shared records are never replaced.
    for(const source of imported.experiments)next.experiments.push({...editable(source),id:uid(),published:false,archived:false});
    for(const k of ['model','npu','sdk'])next.presets[k]=[...new Set([...next.presets[k],...imported.presets[k]])];
    return this.save(next);
  }
}
