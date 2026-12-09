# ViT 프로파일링 — 2026-12-03

PE1·2·4 × Batch1·4 × Eager/Compile의 12조건이다. 조건당 first 1회, warmup 10회 후 forward 5회를 캡처했다. 프로파일링 수치는 정식 성능 수치와 분리한다.

```text
config.json
profile_summary.csv
profile_summary.json
comparison_summary.csv
comparison_summary.json
compile_b4_pe2/result.json
figures/
data_availability.json
```

`profile_summary`는 ViT 12조건, `comparison_summary`는 ViT 12조건과 비교에 사용한 BERT 6조건이다. 실제 Task 대응 구간 수는 3~5개이며 trace 누락·repeat 라벨 불일치가 있어 표의 실제 n과 품질 열을 함께 본다.

현재 raw trace와 출력 텐서는 없다. `compile_b4_pe2/result.json` 1개만 전체 기록으로 남아 있으며, 그 안의 절대 경로는 측정 당시 출처다. 이 파일의 status=ok는 당시 실행 상태를 뜻한다.

[정식 성능 결과](../../results/vit_full_20261203T063016Z)
