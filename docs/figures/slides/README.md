# 발표용 그림과 표 (영어)

`python scripts/make_slide_figures.py`로 다시 만든다. 숫자 표(CSV)는 드라이브 `analysis/slides/`에 있다. 슬라이드 번호는 [19_presentation_outline.md](../../19_presentation_outline.md) 기준.

| 파일 | 슬라이드 | 내용 | 원자료 |
|---|---|---|---|
| 01_data_funnel.png | 10 | 수집 203,894 → 분석 대상 113,826 | docs_labeled |
| 02_descriptive_table.png | 13 | 기업 x 플랫폼 분석 대상 수와 neg_share (공지의 기술통계 표) | docs_labeled |
| 03_label_validation.png | 10 | 라벨 검증 (부정 F1 0.77, neg_share 0.557 대 0.557, 감정 0.49와 0.57) | kaggle/README, 상운 C1 |
| 04_h5_attention_vs_negativity.png | 14 (핵심) | 언급량과 부정 비율을 각자 정점 대비 %로. 점선은 나중 시기 수준 | daily, hypotheses/h5 |
| 05_h5_drop_bars.png | 14 또는 부록 | 정점 대비 감소율 막대. 검은 선은 상운 정의 | h5, 상운 B4 |
| 06_placebo_announcement_vs_ordinary.png | 15 | 발표 묶음 평균 변화 대 발표 없는 날 분포 | 상운 A3 |
| 07_platform_change_magnitude.png | 15 | 플랫폼별 변화 크기, 발표 날이 오히려 25% 작음 | 가은 E4 |
| 08_apology_only_cases.png | 16 | 사과만 2건은 모두 국회 답변, 둘 다 평소 범위 안 | daily, bundles (이 스크립트에서 계산) |
| 09_h2_compensation_issue.png | 18 | 보상 발표 전후 보상 쟁점 비율 (16/19 증가) | hypotheses/bundles |
| 10_timelines.png | 17 | 기업별 일별 글 수, 발표, 외부 사건, 급등일 | daily, bundles, external_events, 상운 B5 |
| 11_surge_triggers.png | 17 | 급등일 21번의 계기 | 상운 B5 |
| 12_topic_phases.png | 18 | 시기별 토픽 비중 (사고 → 내 할 일 → 보상과 책임) | 상운 D3 |
| 13_emotion_phases.png | 18 | 시기별 분노와 불안 (KOTE) | 상운 C4 |
| 14_platform_differences.png | 19 | 플랫폼별 보정 neg_share와 쟁점 | 가은 E1, E2 |
| 15_rq2_fear_by_breach.png | 19 | 유출 규모와 불안 | 상운 C3 |
| 16_rq3_spillover.png | 19 | 쿠팡 사고 전후 14일 앞선 기업 글 구성 | 가은 F1 |
| 17_hypothesis_summary.png | 7 또는 20 | 가설별 판정 요약 (H2' 보상 쟁점 행 추가) | 17 문서 |
| 18_robustness_matrix.png | 15 | 가설 x 네 설계(전후, 발표 없는 날, 스펙 곡선, 노출 모형) 판정 행렬 | 상운 A3, 가은 spec_verdict, exposure_verdict |
| 19_spec_curves.png | 부록 | 스펙 곡선 영어판 (24 ~ 144가지 분석) | 가은 spec_all |

## 쓸 때 주의

- 04: 부정 비율은 14일 합산(글 100건 이상인 날만)이라 7일보다 부드럽다. 감소율 숫자는 15 문서의 정의(정점 7일 대 나중 시기 합산)다. 롯데카드 뒷부분은 글이 적어 선이 끊긴다.
- 13: KT는 마지막 구간(D91 ~ 180)에 분노가 다시 내려간다. "분노가 계속 올랐다"고 말하지 않는다.
- 16: "Also about Coupang" 글은 대부분 KT, 롯데카드 검색에 걸린 쿠팡 기사의 뉴스 댓글이다. 언론 의제 전이로 설명한다.
- 감정 그림(13, 15)은 정확도 0.57 라벨이라 수준보다 순서와 방향만 말한다.
