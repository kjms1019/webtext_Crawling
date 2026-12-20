# 교수님 피드백 보완 그림 (한국어)

`python research/junmo/make_feedback_figures.py`로 다시 만든다. 원자료는 드라이브 `analysis/junmo/`와 `analysis/stat_tests/{base,bert,kote}/`다. 원고는 [21_feedback_report_section.md](../../21_feedback_report_section.md), 가설 번호는 발표 슬라이드 기준이다.

| 파일 | 발표 위치 | 원고 | 내용 |
|---|---|---|---|
| f01_method_compare.png | 12-1 (새 장) | 2절 | 정답 test 204개 macro-F1과 95% CI, Qwen과의 McNemar p. 감성사전·TF-IDF·KOTE는 유의하게 낮고 BERT 둘은 차이 유의하지 않음 |
| f02_gtest_vs_ordinary_days.png | 14 | 3절 | G-test 유의 비율: 발표 묶음 92% 대 발표 없는 날 79% (Qwen). 세 라벨, 과산포 보정 전후 |
| f03_placebo_permutation.png | 14 또는 16 | 3절, 4.3·4.4절 | H2~H5 위약 순열 검정 분포(1만 번)와 실제 발표 평균. 상운 결과와 p값이 같다(스크립트가 확인) |
| f04_verdict_table.png | 16 (대체) | 4.1절 | 가설 판정 요약표 |
| f05_h1_volume_vs_negativity.png | 17 | 4.2절 | H1: 글 수 96~99% 감소 대 부정 비율 6~34% 감소 (95% CI) |
| f06_robustness_verdicts.png | 새 장 (결과 끝) | 5절 | 세 라벨(Qwen, KcELECTRA, KOTE) 판정 비교 |
| f07_h1_by_label.png | 강건성 장 또는 부록 | 5절 | 기업별 부정 비율 감소율을 세 라벨로. 쿠팡만 라벨에 따라 갈림 |
| f08_levels_by_label.png | 한계 (24) 또는 부록 | 5절, 6절 | 플랫폼·기업별 부정 비율 수준이 라벨마다 다름 → 기업 간 순위를 해석하지 않는 이유 |

## 쓸 때 주의

- f01: 정답 600개는 AI 라벨이다. "정확도"는 AI 정답과의 일치도라는 각주를 지우지 않는다.
- f03: H4 가로축은 글 수 로그 비, 나머지는 %p다. 회색 분포는 같은 기업 발표일 ±14일 안의 발표 없는 날에서 뽑았다.
- f07, f08: 쿠팡의 장기 부정 비율 변화와 기업 간 수준 차이는 라벨에 민감하다. 결론으로 쓰지 않는다.
- 기존 발표 그림(영어)은 [../slides/](../slides/)에 있다. 발표 18장 그림의 p값(0.54, 0.55, 0.29)은 f03·f04의 주 검정 p로 바꾼다.
