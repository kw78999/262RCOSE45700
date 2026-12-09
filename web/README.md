# NPU Lab

FuriosaAI NPU 실험의 집계 결과를 기록하고 Eager·Compile을 비교하는 팀 공동 대시보드입니다.

- 사이트: https://bespoke-babka-addccf.netlify.app/
- 정적 화면: Netlify / API: Netlify Functions / 공동 저장: Supabase PostgreSQL
- 실제 NPU 작업 실행은 하지 않습니다. 기존 LLM 시제품의 출력 256토큰·고정 크기 KV cache·Median 기준을 유지합니다. 연구 대상이나 측정 규칙 변경은 별도 반영이 필요합니다.

## 팀 사용 방법

1. 사이트에서 **팀 편집 모드**를 누르고 팀 공용 편집 코드를 입력합니다. 개인 계정은 필요하지 않습니다.
2. 실험을 만들고 작성자 표시와 환경 정보를 기록합니다.
3. 결과 입력 화면에서 표 또는 CSV로 결과를 입력하고 저장합니다.
4. 다른 팀원은 같은 코드로 편집 모드를 열고 **최신 결과 불러오기**를 누르면 저장된 결과를 볼 수 있습니다. 실시간 자동 동기화는 아직 제공하지 않습니다.
5. 외부에 공유할 실험은 **공개하기**를 누릅니다. 공개 전 실험은 편집 모드에서만 보입니다. 공개한 실험은 누구나 조회하고 분석·추천 화면에서 사용할 수 있습니다.

편집 권한은 브라우저별 최대 8시간 유지됩니다. 작성자 이름은 직접 입력하는 표시이며 본인 인증이 아닙니다. 팀 코드 보유자는 팀 실험을 모두 편집할 수 있습니다.

동일 실험을 동시에 수정하면 먼저 저장된 내용을 보존하고 후속 저장을 충돌로 차단합니다. 입력 내용 백업 후 최신 결과를 불러와 다시 반영하세요. 보관함은 복원 가능하며 영구 삭제하지 않습니다. JSON 복원은 기존 데이터를 덮어쓰지 않고 새로운 비공개 실험으로 추가합니다.

## 최초 배포 설정

1. Supabase SQL Editor에서 `supabase/001_shared_workspace.sql` 전체 실행. 마지막 결과의 `schemaVersion: 2`를 확인합니다.
2. Netlify에 GitHub 저장소를 연결하고 다음 환경 변수를 Functions 런타임에 등록합니다.
   - `SUPABASE_URL`: Supabase 프로젝트 HTTPS URL
   - `SUPABASE_SECRET_KEY`: 서버 전용 Supabase secret key
   - `TEAM_EDIT_KEY`: 팀 공용 편집 코드. 추측하기 어려운 16~256자 사용
3. main 브랜치에 push하면 `netlify.toml` 설정으로 배포합니다. Build command: `npm run build`, Publish directory: `public`, Functions directory: `netlify/functions`.
4. `/api/health`에서 `ok: true`, `database: ready`, `schemaVersion: 2` 확인.
5. 실제 편집 코드를 입력하여 실험 생성·저장·새로고침 유지 여부를 확인합니다.

비밀키와 편집 코드는 GitHub 또는 public 디렉터리에 넣지 않습니다. Supabase 테이블과 RPC는 anon/authenticated 역할 접근을 막고, 서버 함수가 service_role 권한으로 접근합니다. 공개 조회는 공개·미보관 실험으로 제한됩니다. 편집 세션은 HttpOnly 쿠키이며 HTTPS에서 Secure 속성을 사용합니다. 편집 코드를 변경하면 기존 세션이 무효화됩니다.

## 개발 및 검증

Node.js 22 이상이 필요합니다.

```sh
npm ci
npm test
npm run build
npm start -- --test-db
```

로컬 주소는 http://127.0.0.1:4175 입니다. `--test-db`는 메모리상의 임시 PostgreSQL을 사용하며 서버 종료 시 사라집니다. 편집 코드는 터미널에 표시되고 실제 배포 DB에는 영향을 주지 않습니다.

실제 환경 변수를 셸에 설정한 뒤 `npm start`를 실행하면 해당 DB에 연결됩니다. `.env` 파일 자동 로딩은 하지 않습니다.

테스트는 계산·검증 로직, 실제 SQL의 트랜잭션·권한·수정 충돌, 공개/비공개 분리, 편집 세션, JSON 복원을 검증합니다.

## 코드 구성

- `public/src/app.js`: 화면과 사용자 흐름
- `public/src/shared-storage.js`: 비동기 공동 저장, 변경 비교, 버전 충돌 처리
- `public/src/analysis.js`: 비교·손익분기·추천 계산
- `netlify/lib/service.mjs`: 인증, 입력 검증, Supabase RPC 연결
- `supabase/001_shared_workspace.sql`: 스키마, 접근 제한, 원자적 저장 RPC
- `tests/`: 단위 및 PostgreSQL 통합 검증

추천은 저장된 동일 조건의 측정값에 기반하며 출력 검증 통과 결과만 사용합니다. 미측정 조건에 대한 보간 또는 실제 장비에서의 성능 보장은 하지 않습니다.
