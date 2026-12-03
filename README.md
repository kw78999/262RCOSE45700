# RNGD Eager vs. Compile Benchmark

**FuriosaAI RNGD NPU에서 ResNet50, BERT-base, ViT-B/16의 PyTorch Eager·Compile 추론을 비교하는 실험 저장소입니다.**

CNN과 Transformer를 대상으로 반복 추론 지연시간, 초기 실행 비용, 배치 크기 및 PE(Processing Element) 구성에 따른 성능 변화를 측정합니다. 실행 경로와 CPU fallback을 확인하고, 프로파일링을 통해 성능 차이가 발생하는 구간을 분석합니다.

이 README는 **2026년 12월 4일 기준** 메인 브랜치에 포함된 실험을 요약합니다.

[ResNet 실험](Resnet/Phase_2/REPORT.md) · [BERT 실험](BERT/RESULTS.md) · [ViT 실험](ViT/vit_scaling/runs/20261118T081725Z-a6c274/report.md) · [공통 벤치마크](bench/README.md)

## 연구 질문

- Compile은 Eager보다 반복 추론을 얼마나 단축하며, 초기 비용을 회수하려면 몇 번 호출해야 하는가?
- 배치 크기가 커지면 지연시간·처리량과 Eager/Compile의 성능 차이는 어떻게 변하는가?
- 여러 PE를 하나로 묶는 **fusion**과 PE를 나눠 여러 인스턴스를 실행하는 방식은 각각 어떤 이점이 있는가?
- 관측한 차이는 NPU 실행, 호스트 디스패치, 데이터 전송, CPU fallback 중 어느 구간과 관련되는가?

## 실험 대상

| 모델 | 구조·작업 | 가중치 | 입력 |
| --- | --- | --- | --- |
| ResNet50 | CNN · 이미지 분류 | `ResNet50_Weights.IMAGENET1K_V2` | BF16, `[B, 3, 224, 224]` |
| BERT-base | Encoder Transformer · 문장 감성 분류 | `textattack/bert-base-uncased-SST-2` | 길이 128, int32 token IDs, BF16 additive attention mask |
| ViT-B/16 | Vision Transformer · 이미지 분류 | `ViT_B_16_Weights.IMAGENET1K_V1` | BF16, `[B, 3, 224, 224]`, 이미지당 197 tokens |

모두 사전 학습 모델의 **추론 실행 방식**을 연구합니다. ResNet은 NPU 실행을 위한 BN folding·Conv 출력 채널 분할을 적용했고, BERT는 CPU에서 attention mask를 준비합니다. ViT의 최종 비교에서는 양쪽 모드의 MHA fastpath를 끄고 CPU fallback을 차단했습니다. 구체적인 변경 사항은 아래 모델별 요약에 설명합니다.

## 대표 결과

아래 값은 입력을 NPU에 미리 올린 상태의 **배치 1회 forward + stream 동기화 시간**입니다. 외부 H2D/D2H 전송과 첫 호출은 제외합니다. 배속은 반올림 전 Eager 대표값을 Compile 대표값으로 나눈 값입니다. ResNet50은 **BN folding·Conv 출력 채널 분할을 적용한 변형**의 측정값입니다.

| 모델 | PE 수 | Batch | Eager (ms) | Compile (ms) | 배속 (E/C) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 | 1 | 1 | 20.566 | 6.726 | 3.06× |
| ResNet50 | 4 | 1 | 17.158 | 1.999 | 8.58× |
| ResNet50 | 4 | 4 | 17.752 | 2.411 | 7.36× |
| BERT-base | 1 | 1 | 18.471 | 2.035 | 9.08× |
| BERT-base | 1 | 64 | 88.241 | 74.230 | 1.19× |
| BERT-base | 4 | 64 | 31.873 | 22.405 | 1.42× |
| ViT-B/16 | 1 | 1 | 45.095 | 3.671 | 12.28× |
| ViT-B/16 | 4 | 1 | 44.889 | 1.830 | 24.52× |
| ViT-B/16 | 4 | 4 | 124.300 | 5.547 | 22.41× |

**집계 기준과 출처**

- **ResNet·BERT:** 12월 2일 시작한 공통 벤치마크. 워밍업 10회, 반복 500회, 독립 3 trial. 대표값은 **trial별 중앙값의 중앙값**입니다. [ResNet CSV](bench/results/resnet_full_20261202T131442Z/condition_summary.csv), [BERT CSV](bench/results/bert_full_20261202T003906Z/condition_summary.csv)
- **ViT:** 11월 18일 시작한 PE 확장 실험의 정식 측정. 조건별 공통 워밍업 100–180회, trial당 반복 500회 이상·측정 합계 10초 이상, 독립 3 trial. 대표값은 **trial별 평균의 중앙값**입니다. [ViT CSV](ViT/vit_scaling/runs/20261118T081725Z-a6c274/condition_summary.csv)

모델마다 작업과 측정 규약이 다르므로 이 표는 모델 간 성능 순위가 아닙니다. ViT 상세 보고서의 배속은 *paired trial별 배속의 중앙값*이므로 위의 대표값 비율과 소폭 다를 수 있습니다.

관측 범위에서 Compile은 세 모델 모두 반복 추론 시간을 줄였습니다. 다만 **배치 확대에 따른 배속 변화, PE 확장 효과, 초기 비용은 모델마다 달랐습니다.** BERT는 1 PE에서 배치가 1→64로 커지며 배속이 9.08×→1.19×로 줄었고, ViT는 4 PE에서 8 PE로 늘려도 B1 Compile 지연이 더 줄지 않았습니다.

## 모델별 실험 요약

### ResNet50 — 실행 호환성, 배치 확대, PE 확장

1. **실행 가능한 모델 구성 확보:** SDK 2026.4.0·BF16·CPU fallback 차단 조건에서 BatchNorm 실행 실패와 일부 Conv의 `LowLevelTailCrop` 컴파일 오류를 확인했습니다. Conv–BN 53쌍을 FP32에서 결합하고, `layer4.0/1/2.conv2`를 출력 128채널씩 4분기로 나눠 concat한 뒤 BF16으로 변환하는 `bn_folded_output_split128` 구성으로 전체 모델 실행을 확보했습니다.
2. **배치 스케일링:** Phase 2의 4 PE Compile에서 B1·4·8·16·32·64·128·256의 측정을 완료했고, **B2는 컴파일에 실패**했습니다. B128은 약 **7,387 images/s**, B256은 약 **7,317 images/s**로, 해당 두 배치에서는 배치 확대에 따른 추가 처리량 증가가 없었습니다. 두 수치는 각각 워밍업 10회 후 반복 50회 × 3 trial을 합산한 값이며, 합성 입력과 **출력 CPU 복사까지 포함한 `forward_to_cpu`** 기준입니다.
3. **PE×배치 확장:** PE 1·2·4 × B1·16·64 × Eager/Compile의 **18조건을 조건당 1 trial**로 측정했습니다. 일부 Eager 조건은 실패 연산을 포함한 모듈에 배치 분할을 추가했으며, B16·64에서 1·2 PE는 batch 1씩, 4 PE는 batch 8씩 분할합니다. 이 비교에는 PE 수와 분할 방식의 영향이 함께 포함됩니다. 여러 job이 병렬 컴파일한 이력이 있어 첫 호출 시간의 조건 간 비교에도 제약이 있습니다.
4. **공통 규약 재측정:** ViT용으로 전처리한 실제 이미지 4장의 BF16 텐서를 재사용해 PE 1·2·4 × B1·4 × 두 모드 × 3 trial, **36개 trial**을 완료했습니다. B1 Compile은 1→4 PE에서 6.726→1.999 ms로 약 **3.37×** 빨라졌습니다. B4 Eager의 일부 모듈에는 1 PE에서 batch 1씩, 2 PE에서 batch 2씩 분할하는 추가 처리를 적용합니다. **B1 전체와 B4·4 PE에는 이 추가 배치 분할을 적용하지 않습니다.**

자료: [Phase 1 상태](Resnet/Phase_1/STATUS.md) · [Phase 2 보고서](Resnet/Phase_2/REPORT.md) · [PE×배치 보고서](Resnet/Phase_2/results/fusion-matrix-20261125/MATRIX_REPORT.md) · [최근 결과·그래프](bench/results/resnet_full_20261202T131442Z) · [현재 모델 구현](bench/plugins/resnet.py)

### BERT-base — 배치별 배속 변화와 PE 배치 전략

1. **기본 비교와 배치 확대:** 1 PE·길이 128에서 B1·2·4·8·16을 조건당 3 trial로 비교한 뒤, B32·64를 조건당 1 trial로 추가 측정했습니다. 당시 규약은 워밍업 10회·반복 50회였습니다. 해당 범위에서 배치가 커질수록 Eager/Compile의 배속이 줄어드는 추세를 확인했습니다.
2. **PE fusion:** PE 1·2·4에서 지연시간을 비교했습니다. 최근 공통 측정에서는 PE 1·2·4 × B1·4·16·64 × 두 모드 × 3 trial, **72개 trial**을 완료했습니다. B64 Compile은 1→4 PE에서 74.230→22.405 ms로 약 **3.31×** 빨라졌습니다.
3. **동시 인스턴스 처리량:** 동일한 PE 4개를 `4 PE × 1개`, `2 PE × 2개`, `1 PE × 4개` 인스턴스로 구성했습니다. 초기 Compile 전용 실험 이후, 총 배치 16·64 × 세 구성 × 두 모드 × 3 trial의 **36개 구성별 trial**을 완료했습니다.

아래 처리량은 총 배치 크기(인스턴스별 batch의 합)를 맞춘 동시 실행의 **3 trial 중앙값**입니다. 각 인스턴스는 워밍업 10회를 마친 뒤 공통 ready/go 신호를 받아 500회 반복 구간을 시작합니다. 처리량은 `총 배치 크기 × 500`을 **실제 가장 이른 시작부터 가장 늦은 종료까지**의 시간으로 나누므로 인스턴스 간 시작 시차도 포함합니다.

| 총 배치 크기 | 모드 | 4 PE × 1 (문장/s) | 2 PE × 2 (문장/s) | 1 PE × 4 (문장/s) |
| ---: | --- | ---: | ---: | ---: |
| 16 | Compile | 2,033.80 | 1,950.60 | **2,512.87** |
| 64 | Compile | 2,851.02 | 3,315.39 | **3,637.59** |
| 16 | Eager | **866.99** | 801.77 | 670.79 |
| 64 | Eager | 1,994.29 | 1,939.34 | **2,119.23** |

Compile에서 `1 PE × 4개`는 `4 PE × 1개` 대비 약 **1.24× / 1.28×**의 처리량을 보였습니다. Eager의 총 배치 16에서는 순서가 역전되어, PE 분할이 모든 실행 모드에서 유리하지는 않았습니다.

입력은 고정 문장 16개에서 선택하며 B>16이면 순환 반복하고 길이 128로 padding·truncation합니다. BERT의 `create_bidirectional_mask`를 입력 mask를 그대로 반환하는 함수로 패치하고, CPU에서 만든 BF16 `[B,1,128,128]` additive mask를 NPU로 전달합니다. `input_ids`·`token_type_ids`는 int32이며, 최근 공통 측정에서는 `position_ids`도 int32로 명시합니다. 패치와 입력 구성은 [BERT 모델 코드](BERT/vitstyle/bert_model.py)에 있습니다.

자료: [B1–16](BERT/RESULTS.md) · [B32·64](BERT/RESULTS_b32_b64.md) · [PE fusion](BERT/RESULTS_pe_fusion.md) · [초기 처리량](BERT/RESULTS_pe_throughput.md) · [최근 지연시간](bench/results/bert_full_20261202T003906Z) · [최근 처리량 CSV](bench/results/bert_tp_20261202T071917Z/tp_condition_summary.csv)

### ViT-B/16 — Attention 실행 경로와 손익분기점 검증

1. **Pilot 및 실제 이미지 검증:** B1·4 고정 입력과 shape 전환을 확인하고, cat·coffee·astronaut·rocket 4장의 실제 이미지로 후속 실험을 진행했습니다.
2. **Attention 경로 분석:** 기본 Eager의 native MHA fastpath에서 CPU fallback을 확인했습니다. Attention 부분 Compile과 fastpath 해제 조건을 비교한 뒤, 최종 Eager/Compile 비교에는 양쪽 모두 `fastpath=False`, `cpu_fallback=False`를 적용했습니다.
3. **손익분기점 실측:** 초기 비용과 반복 시간을 이용한 예측에 더해, 별도 프로세스의 누적 실행으로 Compile이 총시간에서 앞서는 지점을 확인했습니다. B1은 **2,514회**, B4는 **2,412회**였습니다.
4. **PE·배치 확장:** `(PE, batch) = (1,1), (1,4), (2,1), (4,1), (4,4), (8,1)`에서 두 모드 각각 3 trial, **정식 36개 trial**을 완료했습니다. 완료 범위의 최고 정식 처리량은 **4 PE·B4 Compile의 721.1 images/s**입니다. B1 Compile은 4 PE 약 1.830 ms, 8 PE 약 1.890 ms로 추가 개선이 없었습니다.
5. **추가 프로파일링:** 16개 모드·PE·배치 조건 중 14개 실행을 완료해 NPU Task, forward 잔여 시간, H2D/D2H를 분리 관측했습니다. 프로파일러 오버헤드를 포함하므로 정식 성능값과 합산하지 않습니다.

PE 확장 연구는 **부분 완료**입니다. B16 이상의 정식 비교와 300초 지속 실행 검증은 완료되지 않았으며, 컴파일 환경 오류·시간 제한·메모리 제한에 따른 미완료 사유를 원본 보고서에 남겼습니다.

자료: [Pilot](ViT/vit_pilot/README.md) · [Attention 분석](ViT/vit_pilot/ATTENTION_README.md) · [동일 경로 비교·누적 검증](ViT/vit_pilot/fastpath_compare_runs/20261104T172746Z-e1b86b/report.md) · [PE 확장 보고서](ViT/vit_scaling/runs/20261118T081725Z-a6c274/report.md) · [추가 프로파일링](ViT/profiling/batch_pe/runs/20261124T181821Z/REPORT.ko.md)

## 초기 비용과 손익분기점

반복 추론이 빨라도 첫 호출 비용을 회수하기 전에는 누적 실행 시간이 더 길 수 있습니다. 초기 BERT·ViT 비교에서는 다음 모델을 사용했습니다.

```text
A = runner 준비 시간 + 첫 호출 시간 + 워밍업 시간 합계
T(N) = A + N × 반복 추론 평균 시간

Eager의 반복 시간이 Compile보다 길 때:
N_win = max(1, floor((A_compile - A_eager) / (t_eager - t_compile)) + 1)
```

`N`은 첫 호출과 워밍업을 마친 뒤의 **추가 배치 호출 횟수**입니다. 모델 로드·외부 입력 전송 등은 이 식에서 제외하며, 첫 호출 전체를 순수 컴파일 시간으로 해석하지 않습니다.

| ViT 조건 (1 PE) | 예측 N_win, 3 trial 중앙값 | 별도 누적 실행의 첫 우위 | 관측 종료까지 우위 유지 |
| --- | ---: | ---: | ---: |
| B1 | 2,468회 | 2,514회 | 2,962회까지 |
| B4 | 2,413회 | 2,412회 | 2,896회까지 |

출처는 [fastpath-off 초기 비교](ViT/vit_pilot/fastpath_compare_runs/20261104T172746Z-e1b86b/report.md)이며 워밍업 5회·반복 50회 규약입니다. 이 값을 이후 PE 확장 실험의 손익분기점으로 사용하지 않습니다. 초기 [BERT 보고서](BERT/RESULTS.md)의 손익분기점은 **예측값이며 누적 교차를 실측하지 않았습니다**. 공통 `bench`의 손익분기 그래프도 기록 범위를 넘는 구간은 반복 대표값으로 연장하므로 누적 실행 검증과 구분합니다.

## 측정 방법과 해석 범위

최근 ResNet·BERT 공통 벤치마크의 규약은 다음과 같습니다. 이전 실험의 반복 수·타이머·집계 방식은 각 보고서에 따로 기록합니다.

| 항목 | 공통 벤치마크 기준 |
| --- | --- |
| 실행 | `eval()` / `inference_mode()`, 모델·부동소수점 입력 BF16, `cpu_fallback=False` |
| Compile | `torch.compile(model, backend=furiosa.torch.backend)` |
| 독립 trial | 조건당 3회, 매번 새 프로세스·새 컴파일 캐시 |
| 호출 순서 | 첫 호출 1회 → 워밍업 10회 → 측정 500회 |
| 타이머 | stream 동기화 → `perf_counter_ns` → forward → stream 동기화 |
| 제외 구간 | 모델·입력 준비, 외부 H2D/D2H, 출력 검증 |
| 대표값 | trial별 중앙값의 중앙값; 평균·SD·분위수는 보조 지표 |
| 기록 | 설정, 원시 호출 시간, 출력 검사, trial별 통계, 조건별 CSV·그래프 |

별도 프로파일링에서는 작은 배치 Eager에 다수의 NPU Task와 Task 사이 공백이 관측됐고, Compile에서는 Task 수와 호출 시간이 줄었습니다. 이는 호스트 제출·대기 등 실행 오버헤드가 성능 차이와 관련됨을 보여줍니다. 다만 **NPU Task 수는 커널 수나 fusion 횟수가 아니며**, forward 시간에서 Task 시간을 뺀 값도 순수 CPU 시간은 아닙니다. [BERT 프로파일 요약](bench/profiles/summary_20261202/profile_summary.csv), [ViT 측정 정의](ViT/profiling/batch_pe/runs/20261124T181821Z/REPORT.ko.md)

출력 검증의 범위는 실험마다 다릅니다. **초기 모델별 비교**는 최대·평균 절대오차, cosine similarity, Top-1 일치 등을 보고했습니다. **최근 ResNet·BERT 공통 지연시간 측정**은 첫 호출·마지막 워밍업·마지막 반복 출력의 형상과 NaN/Inf를 검사하고 예측 클래스를 기록하며, 마지막 반복의 출력 텐서를 저장합니다. 이 검사 자체로 Eager/Compile 간 수치적 동등성을 판정하지는 않습니다. [공통 worker](bench/worker.py)

Top-1 일치는 정답 데이터셋의 accuracy가 아니며, 허용 오차가 미정인 비교는 합격 판정을 보류합니다. BF16은 모델·입출력의 표기이고 SDK의 implicit casting이 켜져 있어 모든 내부 연산의 정밀도를 보장하지 않습니다. 고정 문장·이미지 반복 입력과 제한된 trial의 결과를 전체 데이터셋 정확도나 장시간 서비스 성능으로 일반화하지 않습니다.

## 저장소 구조

메인 브랜치 기준입니다.

```text
.
├── Resnet/                  # ResNet50 모델 변형·실행·분석
│   ├── Phase_1/             # 실행 호환성, 초기 비교, 모듈별 측정
│   └── Phase_2/             # 배치 스케일링, PE fusion, 원본 결과
├── BERT/
│   ├── RESULTS*.md          # 초기 배치·PE·동시 처리량 보고서
│   └── vitstyle/            # BERT 실행·분석·프로파일링 코드
├── ViT/
│   ├── preflight/           # 실행 환경·지원 경로 점검
│   ├── data/                # 실제 이미지와 출처·준비 코드
│   ├── vit_pilot/           # Pilot, Attention, 손익분기점 검증
│   ├── vit_scaling/         # PE·배치 확장 및 정식 결과
│   └── profiling/           # 실행 구간·전송·프로파일링 분석
├── bench/                   # 모델 공통 측정 파이프라인
│   ├── plugins/             # 모델별 입력·모델 준비
│   ├── results/             # 공유용 설정·요약 CSV·그래프
│   ├── profiles/            # 성능 측정과 분리한 프로파일 결과
│   └── plots/               # 반복 분포·첫 호출·손익분기 그래프
└── warmup_check/            # 공통 워밍업 규약 검토 자료
```
