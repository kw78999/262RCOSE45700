# bench — 세 모델 공통 벤치마크 파이프라인

> ViT 결과: [2026-12-03 공통 벤치마크](results/vit_full_20261203T063016Z) · [프로파일링](profiles/20261203T112912Z/README.md).

BERT/vitstyle 파이프라인(`bert_run.py`/`bert_worker.py`/`common.py`/`bert_analyze.py`)을
모델 독립적으로 일반화한 것. 팀원 기존 코드(`262RCOSE45700-kjm/ViT`, `/root/Resnet`)는
읽기 전용으로만 참조하며 수정하지 않는다.

## 측정 기준 (2026-12-02 확정, warmup_check/ 그래프 근거)

| 항목 | 기준 |
|---|---|
| 웜업 | **10회 고정** |
| 반복 | **500회 고정** (시간 기반 정지 없음) |
| trial | **독립 3회**, trial마다 **새 프로세스 + 새 컴파일 캐시** (기존 캐시 존재 시 에러) |
| 첫 호출 | `phase='first'`로 기록, 통계 제외, `first_call_ms`로 별도 보고 |
| 타이머 | `common.timed_call`: synchronize → `perf_counter_ns` 시작 → forward → synchronize → 끝 |
| 타이머 제외 | H2D 입력 전송(측정 전 1회 상주), D2H 결과 회수(측정 밖 `to_cpu`) |
| 원시값 | 모든 호출(first/warmup/repeat)을 `phase`, `iteration`, `elapsed_ms`로 `result.json`에 저장 |
| 대표값 | **trial별 중앙값의 3-trial 중앙값** (`representative_ms`). 보조: 풀링 평균±SD, p95, p99 |
| 공통 그리드 | PE 1·2·4 × batch 1·4 × eager/compile |
| 기타 | `cpu_fallback=False` 사후 검증, `set_fusion(pe)` 프로세스당 1회, inference_mode |

## 모델별 입력 명세

| 모델 | 입력 | shape / dtype | 비고 |
|---|---|---|---|
| bert | 자작 문장 16개 중 앞 B개 (vitstyle `bert_model.SENTENCES`) | ids int32 [B,128], 마스크 BF16 [B,1,128,128] (CPU 생성) | seq_len 128, `padding='max_length'`, truncation. `--bert-posid-int32`(기본 켬): int64 posid는 fusion 2 eager 컴파일 실패 |
| vit | 실이미지 4장 (cat/coffee/astronaut/rocket), B>4는 반복 | BF16 [B,3,224,224] | ViT 11-18 런의 `inputs/b{N}_bf16.pt`를 sha256 검증 후 로드 (`image_inputs.py`) |
| resnet (예시) | 위와 동일한 실이미지 | BF16 [B,3,224,224] | 기존 /root/Resnet은 randn+bn-folded 변형이라 직접 비교 불가 |

ViT 플러그인은 2026-12-03 공통 36 job에 사용한 버전이며 MHA fastpath를 비활성화하고 top1을 기록한다. 모델별 검증 범위와 실행 변형은 각 결과 보고서를 참고한다.

## 플러그인 추가 방법

`bench/plugins/<이름>.py`에 세 함수를 구현하면 끝 (`plugins/__init__.py` 참고):

- `prepare(batch, cfg)` → `{'model': BF16 eval CPU 모델, 'inputs': CPU 텐서 또는 dict, 'call': fn(runner, inputs)→출력, 'meta': 입력 명세 dict}`
- `to_cpu(raw_output)` → float CPU 텐서 (타이머 밖에서 호출됨)
- `check(cpu_tensor, batch)` → 검증 메타 dict (이상 시 raise)

실행: `python bench/runner.py --model <이름> ...`

## 실행 명령어

```bash
# 본 측정 (공통 그리드, 3 trial)
/root/venv/bin/python bench/runner.py --model bert

# 그리드/모드 지정
/root/venv/bin/python bench/runner.py --model bert --pes 1,2,4 --batches 1,4 \
    --modes eager,compile --trials 3 --device furiosa:0

# 계획만 확인 (NPU 미사용)
/root/venv/bin/python bench/runner.py --model bert --dry-run

# 요약 (trial_summary.csv, condition_summary.csv → 런 폴더)
python3 bench/analyze.py bench/runs/<RUN>

# 시각화 4종 (matplotlib 필요; → <RUN>/figures/)
python bench/plots/box.py bench/runs/<RUN>          # 조건별 바이올린+박스, trial 중앙값 표시
python bench/plots/iterations.py bench/runs/<RUN>   # 회차별 시간 (웜업→측정, 10회차 점선)
python bench/plots/first_call.py bench/runs/<RUN>   # 첫 호출 vs 정상 상태 중앙값
python bench/plots/breakeven.py bench/runs/<RUN>    # 누적 시간 eager vs compile 손익분기점

# ViT 11-18 런(기존 결과)을 같은 기준으로 분석 (repeat 앞 500회 절단, NPU 미사용)
python3 bench/analyze.py --vit-legacy \
    /root/262RCOSE45700-kjm/ViT/vit_scaling/runs/20261118T081725Z-a6c274 --out <OUT>
python bench/plots/box.py --vit-legacy <위 경로> --out <OUT>   # 나머지 플롯도 동일
```

## 묶기(지연 시간) vs 나누기(처리량) 실험

- **묶기 (지연 시간)**: `runner.py`/`worker.py`. PE를 fusion으로 묶어 **인스턴스 1개**의
  호출 지연을 잰다. 조건당 프로세스 1개, 대표값은 trial 중앙값의 중앙값.
- **나누기 (처리량)**: `throughput.py`/`throughput_worker.py`. 같은 PE 4개를
  {4x1 / 2x2 / 1x4} = fusion × 인스턴스로 나눠 **동시에** 돌리고, 같은 총 문장 수를
  처리하는 처리량을 잰다. 인스턴스마다 별도 프로세스·장치(furiosa:0..n-1)·새 캐시,
  첫 호출→웜업 10회 후 ready/go 배리어로 **반복 500회를 동시에 시작**,
  처리량 = 총 문장 수 ÷ (가장 이른 시작~가장 늦은 종료, CLOCK_MONOTONIC).
  3 trial, 대표값은 trial 처리량의 중앙값. 원시값은 cases/<케이스>/inst{i}.json.
  (기존 BERT/vitstyle `bert_pe_throughput.py`(200회×1회 실행, compile만)를 통일 기준으로 대체)

```bash
# 처리량 본 측정 (총 16·64 × 4x1/2x2/1x4 × eager/compile × 3 trial)
/root/venv/bin/python bench/throughput.py --model bert

# 계획만 확인 (NPU 미사용)
/root/venv/bin/python bench/throughput.py --model bert --dry-run

# 요약 + 그래프
python3 bench/throughput_analyze.py bench/runs/<tp_RUN>
python bench/plots/throughput.py bench/runs/<tp_RUN>
```

## 프로파일링 (성능 수치와 분리)

`FURIOSA_TORCH_PROFILE=trace` + `furiosa.torch.profiler.Profiler`는 오버헤드가 있어
(ViT 11-24 대조 실험에서 eager 약 1.43배), **프로파일링 수치는 성능 수치로 쓰지 않는다.**
프로파일 런은 `bench/profiles/`에, 성능 런은 `bench/runs/`에 분리 저장된다.

```bash
# 측정이 돌고 있지 않을 때만. PE1 × b1/b64 × eager/compile, 조건당 새 프로세스·새 캐시,
# 첫 호출+웜업 10회는 프로파일 밖, 프로파일 켜고 5회만 캡처
/root/venv/bin/python bench/profile_bert.py

# PE 수 변경 (런 전체에 한 PE; 조건 폴더명은 <mode>_b<batch>_pe<pe>)
/root/venv/bin/python bench/profile_bert.py --pe 4 --conds compile_b1

# trace 요약: forward당 NPU 연산 수 / NPU 실행 합 / 연산 간 공백(호스트 비용)과 비율
python3 bench/profile_summary.py bench/profiles/<TS> [--plot]
```

trace는 Chrome trace JSON이라 변환 없이 https://ui.perfetto.dev 나 chrome://tracing에서
바로 열 수 있다. NPU 실행은 `npu<i>pe<j>::Task::<라벨>` 이벤트로 기록된다.

## 결과 구조

배포용 요약은 `bench/results/<model>_full_<UTC>/`에 두며, BERT·ResNet·ViT 모두 아래 형식을 사용한다.

```text
bench/results/vit_full_20261203T063016Z/
  config.json
  condition_summary.csv
  trial_summary.csv
  figures/
bench/profiles/20261203T112912Z/
  config.json
  profile_summary.csv / profile_summary.json
  figures/
```

ViT 요약의 일부 통계는 원시값이 없어 빈칸이다. 정식 성능과 프로파일 요약은 분리 보관한다.
상세 [보고서](reports/vit_20261203/report.md)와 Notion ZIP은 `bench/reports/vit_20261203/`에,
코드·입력 사본·출처·검증 기록은 `bench/.archives/vit_20261203_support/`에 보관한다.
다음은 새 실험 실행 시 생성되는 전체 원시 run 구조이며, 배포용 요약 폴더와 구분한다.

```
bench/runs/<UTC>-<id>/
  config.json            # 그리드, 프로토콜, 대표값 정의
  manifest.json          # worker 목록과 상태
  cases/<case>/result.json   # 원시 timings 전체 + effective 설정 + 출력 검증
  caches/<case>_f{pe}/   # trial별 새 컴파일 캐시
  outputs/               # 마지막 repeat 출력 텐서
  trial_summary.csv / condition_summary.csv / figures/   # analyze·plots 산출물
```
