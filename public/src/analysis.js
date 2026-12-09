export const present=v=>!(typeof v==='string'&&!v.trim())&&v!==null&&v!==undefined&&Number.isFinite(Number(v));
// Workload types: 'llm-generate' keeps the original fixed-256-token generation rules;
// 'encoder-classify' (BERT/ResNet/ViT classification) has no generated output, so rows
// are compared by (input, batch) only. Missing/unknown values mean 'llm-generate'.
export const workloadOf=e=>e?.environment?.workload==='encoder-classify'?'encoder-classify':'llm-generate';
export const inScope=(r,w='llm-generate')=>r.statistic==='Median'&&(w==='encoder-classify'||Number(r.output)===256);
export const eligible=(r,w='llm-generate')=>r.status==='성공'&&r.validation!=='실패'&&inScope(r,w);
export const conditionDims=(w='llm-generate')=>w==='encoder-classify'?['input','batch']:['input','output','batch'];
export const conditionKey=(r,w='llm-generate')=>conditionDims(w).map(k=>r[k]).join('|');
export const completeCondition=(r,w='llm-generate')=>conditionDims(w).every(k=>present(r[k]));
export function pairs(rows,w='llm-generate'){const map=new Map();for(const r of rows){if(!completeCondition(r,w))continue;const key=conditionKey(r,w);if(!map.has(key))map.set(key,{key,input:Number(r.input),output:w==='encoder-classify'?null:Number(r.output),batch:Number(r.batch)});map.get(key)[r.mode]=r;}return [...map.values()].sort((a,b)=>a.input-b.input||a.batch-b.batch);}
export function value(row,key,w='llm-generate'){return row&&eligible(row,w)&&present(row[key])?Number(row[key]):null;}
export function speedup(pair,w='llm-generate'){const e=value(pair?.Eager,'latency',w),c=value(pair?.Compile,'latency',w);return e!==null&&c!==null&&c>0?e/c:null;}
export function breakEven(pair,w='llm-generate'){
  const tE=value(pair?.Eager,'latency',w),tC=value(pair?.Compile,'latency',w);
  const sE=value(pair?.Eager,'setup',w),sC=value(pair?.Compile,'setup',w);
  if([tE,tC,sE,sC].some(x=>x===null))return {kind:'missing',label:'계산할 데이터 부족'};
  const values={tE,tC,sE,sC};
  if(tE<=tC)return {kind:'none',label:'Compile 이득 없음',...values};
  const raw=(sC-sE)/(tE-tC),n=Math.max(1,Math.ceil(raw));
  const firstAdvantage=Math.max(1,Math.floor(raw)+1);
  return {kind:'cross',raw,n,firstAdvantage,label:`손익분기 경계 ${n.toLocaleString('ko-KR')}회`,...values};
}
export function recommend(experiment,{batch,input,count}) {
  const hold=reason=>({kind:'hold',mode:null,reason});
  if(![batch,input,count].every(v=>present(v)&&Number.isSafeInteger(Number(v))&&Number(v)>0))return hold('배치·입력 길이·예상 실행 횟수를 양의 정수로 입력하세요.');
  if(!experiment)return hold('실험을 먼저 선택하세요.');
  const w=workloadOf(experiment);
  if(w==='llm-generate'&&experiment.environment.cachePolicy!=='fixed')return hold('이 실험의 고정 크기 KV cache 전제를 확인하고 환경 정보에 기록하세요.');
  const matched=pairs(experiment.rows.filter(r=>inScope(r,w)),w).find(p=>p.batch===Number(batch)&&p.input===Number(input));
  if(!matched?.Eager||!matched?.Compile)return hold('해당 조건의 Eager·Compile Median 측정 쌍이 없습니다. 근사 추천은 하지 않습니다.');
  if(![matched.Eager,matched.Compile].every(r=>eligible(r,w)))return hold('실행 실패 또는 출력 검증 실패 결과가 있어 추천을 보류합니다.');
  if(![matched.Eager,matched.Compile].every(r=>r.validation==='통과'))return hold('두 방식 모두 출력 검증을 통과해야 추천할 수 있습니다.');
  if(w==='llm-generate'&&![matched.Eager,matched.Compile].every(r=>Number(r.actualOutput)===256))return hold('두 방식 모두 실제로 256토큰을 생성했는지 측정 기록을 확인하세요.');
  if([matched.Eager,matched.Compile].some(r=>present(r.recompiles)&&Number(r.recompiles)>0))return hold(w==='llm-generate'?'Decode 재컴파일이 기록되어 있습니다. 고정 크기 KV cache 전제와 비용 측정을 재확인하세요.':'반복 중 재컴파일이 기록되어 있습니다. 초기 비용 측정 범위를 재확인하세요.');
  if(matched.Compile.cacheState!=='cold')return hold('새 빌드의 Cold 컴파일 비용이 확인되지 않았습니다.');
  if(!['버킷별','전체 빌드'].includes(matched.Compile.costScope))return hold('컴파일 비용의 버킷별·전체 빌드 적용 범위를 기록하세요.');
  const b=breakEven(matched,w);
  if(b.kind==='missing'||b.tE<=0||b.tC<=0)return hold('양수인 총 지연 Median과 두 방식의 초기 비용이 필요합니다.');
  const n=Number(count),totalE=b.sE+n*b.tE,totalC=b.sC+n*b.tC;
  if(!Number.isFinite(totalE)||!Number.isFinite(totalC))return hold('계산 범위를 벗어났습니다. 예상 실행 횟수와 측정값을 확인하세요.');
  const tie=Math.abs(totalE-totalC)<=Number.EPSILON*Math.max(1,totalE,totalC)*4;
  const mode=tie||totalE<totalC?'Eager':'Compile';
  const reason=tie?'두 방식의 예상 누적 시간이 같습니다. 동률에서는 Eager를 선택합니다.':`${n.toLocaleString('ko-KR')}회 호출에서 ${mode}의 초기 비용 포함 예상 총시간이 더 짧습니다.`;
  return {kind:'ready',mode,reason,pair:matched,breakEven:b,totalE,totalC,count:n,
    scope:matched.Compile.costScope,tie,unverified:[matched.Eager,matched.Compile].some(r=>r.validation==='미실시')};
}
// Without explicit digits, keep ~3 significant digits so small latencies stay readable (2.04, 18.5, 88.2).
export function fmt(v,digits){if(v===null||v===undefined||(typeof v==='string'&&!v.trim()))return '—';const n=Number(v);const d=digits??(n===0||!Number.isFinite(n)?0:Math.min(3,Math.max(0,2-Math.floor(Math.log10(Math.abs(n))))));return n.toLocaleString('ko-KR',{maximumFractionDigits:d});}
