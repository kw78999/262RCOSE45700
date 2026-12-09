export const schemaVersion = 2;
export const OUTPUT_TOKENS = 256;
export const BATCHES = [1, 4, 8, 16];
export const INPUT_LENGTHS = [128, 512, 1024, 2048];
export const WORKLOADS = ['llm-generate','encoder-classify'];
// Environment fields that do not apply to a workload and stay hidden in the edit form.
export const hiddenEnvKeys = w => w==='encoder-classify' ? ['cachePolicy','cache'] : [];
export const envFields = [
  ['model','모델 식별자'], ['workload','워크로드 타입'], ['npu','NPU 환경'], ['sdk','Furiosa SDK 버전'],
  ['software','PyTorch · 관련 소프트웨어'], ['precision','정밀도 · 양자화'],
  ['cachePolicy','고정 크기 KV cache 사용'], ['cache','KV cache 용량 · 상세 설정'],
  ['compile','컴파일 범위 · 설정'], ['warmup','워밍업 조건'],
  ['initialState','초기 상태 · 비용 측정 범위']
];
// output stays in the record for compatibility; it is not an editable workload control.
export const fields = [
  ['mode','실행 방식','enum',['Eager','Compile']], ['input','입력 tokens','int'],
  ['batch','배치','positive'], ['repeats','반복 횟수','positive'],
  ['latency','총 지연 Median ms','number'], ['min','총 지연 Min ms','number'],
  ['max','총 지연 Max ms','number'], ['throughput','처리량 Median tokens/s','number'],
  ['prefill','Prefill Median ms','number'], ['decode','Decode Median ms/token','number'],
  ['setup','초기 비용 C (ms)','number'],
  ['costScope','초기 비용 적용','enum',['버킷별','전체 빌드','미확인']],
  ['cacheState','빌드 캐시 상태','enum',['cold','미확인','해당 없음']],
  ['actualOutput','실제 생성 tokens','int'],
  ['statistic','집계 기준','enum',['Median','Mean (이전 기록)']],
  ['recompiles','Decode 재컴파일','int'],
  ['status','실행 상태','enum',['성공','실패']],
  ['validation','출력 검증','enum',['통과','실패','미실시']], ['note','오류 · 메모','text']
];
// Entry-table columns per workload. CSV import/export keeps using the full `fields` list.
const encoderHidden = ['prefill','decode','actualOutput'];
const encoderLabels = {input:'입력 크기',throughput:'처리량 Median samples/s',recompiles:'재컴파일'};
export const fieldsFor = w => w!=='encoder-classify' ? fields :
  fields.filter(([key])=>!encoderHidden.includes(key)).map(([key,label,...rest])=>[key,encoderLabels[key]??label,...rest]);
export const uid = () => crypto.randomUUID();
export function emptyRow(mode='Eager') {
  return {...Object.fromEntries(fields.map(([key])=>[key,''])), mode, output:OUTPUT_TOKENS,
    repeats:10, statistic:'Median', costScope:'버킷별',
    cacheState:mode==='Compile'?'cold':'해당 없음',status:'성공',validation:'미실시'};
}
export function emptyDatabase() {return {schemaVersion,experiments:[],presets:{model:[],npu:['FuriosaAI RNGD'],sdk:[]}};}
export function makeExperiment() {
  return {id:uid(),title:'새 실험',purpose:'',environment:{
    ...Object.fromEntries(envFields.map(([key])=>[key,''])),npu:'FuriosaAI RNGD',workload:'llm-generate',
    precision:'BF16',cachePolicy:'fixed',cache:'고정 크기 KV cache · 용량 및 지원 여부 파일럿 확인',
    warmup:'Warmup 3회 · 본 측정 10회',
    initialState:'Cold 컴파일을 새로 수행. Eager 준비 시간과 Compile 빌드 비용을 추론과 분리.'
  },rows:[],createdAt:new Date().toISOString(),updatedAt:new Date().toISOString()};
}
export function migrateDatabase(source) {
  if(source?.schemaVersion!==1)return source;
  const data=structuredClone(source);data.schemaVersion=schemaVersion;
  for(const e of data.experiments||[]) {
    e.environment={...e.environment,cachePolicy:'unconfirmed'};
    e.rows=(e.rows||[]).map(r=>({...r,statistic:'Mean (이전 기록)',min:'',max:'',
      costScope:'미확인',cacheState:'미확인',actualOutput:''}));
  }
  return data;
}
export function demoDatabase() {
  const d=emptyDatabase(),e=makeExperiment();e.id='demo-experiment';
  e.title='입력 길이·배치별 실행 모드 선택';
  e.purpose='고정 크기 KV cache와 고정 생성 조건에서 16개 조합의 Median 성능, Cold 비용, 예상 호출 횟수에 따른 모드 선택을 살펴봅니다.';
  e.environment.model='Qwen3-1.7B · 후보 / 가상 데이터';e.environment.sdk='선정 예정';
  e.environment.software='선정 예정';e.environment.compile='forward · 설명용';
  for(const batch of BATCHES)for(const input of INPUT_LENGTHS)for(const mode of ['Eager','Compile']) {
    const i=INPUT_LENGTHS.indexOf(input),factor=1+(batch-1)*0.15;
    const eager=Math.round([800,1100,1600,2400][i]*factor);
    const latency=mode==='Compile'?Math.round(eager*(0.65+i*.04)):eager;
    const prefill=Math.round(latency*.2);
    e.rows.push({...emptyRow(mode),input,batch,latency,min:Math.round(latency*.97),
      max:Math.round(latency*1.04),throughput:Number((batch*OUTPUT_TOKENS/latency*1000).toFixed(2)),
      prefill,decode:Number(((latency-prefill)/255).toFixed(3)),setup:mode==='Compile'?14250:250,
      actualOutput:256,recompiles:0,validation:'통과',note:'설명용 가상 데이터. 실제 NPU 측정 결과가 아닙니다.'});
  }
  d.experiments.push(e);return d;
}
