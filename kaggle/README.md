# Kaggle LLM 라벨링

16.7만 행(분석 대상)에 감성, 감정, 쟁점 라벨을 오픈소스 LLM으로 붙인다. 이 컴퓨터(인텔 CPU)로는 몇 달 걸려서 Kaggle 무료 GPU(T4 x2, 주 30시간)를 쓴다.

## 준비 (한 번)

1. Kaggle 가입 후 Settings에서 **휴대폰 인증** (GPU와 인터넷을 쓰려면 필요)
2. `python scripts/export_for_kaggle.py` → `DATA/kaggle/`에 `to_label.csv`, `gold_items.csv` (드라이브 `kaggle/`에도 있다)
3. Kaggle > Datasets > New Dataset, 이름 `webtext-label`, **Private**. 위 두 파일과 `kaggle/label_llm.py`를 올린다
4. Kaggle > Code > New Notebook > File > Import Notebook으로 `kaggle/label_llm.ipynb`를 올린다

## 실행

노트북 첫 셀의 안내를 따른다. 순서는 정답 600건으로 Qwen2.5-7B와 EXAONE-3.5-7.8B를 비교하고, 더 나은 쪽으로 전체를 돌리는 것이다.

- 정답 비교 결과는 `out/eval_qwen.csv`, `out/eval_exaone.csv`. 감성 macro-F1(dev)이 높은 모델을 고른다. test 점수는 보고서에 그대로 적는다.
- 전체 예상 시간: GPU 2장 합쳐 8 ~ 15시간 (첫 1,000건 뒤 로그의 "남은 시간"으로 확인). 세션 한 번(12시간)에 안 끝나면 이어받는다.
- 출력은 `out/full_{모델}_*.jsonl`. key는 `company|doc_id`, 라벨은 한국어(관련, 감성, 감정, 쟁점 7개), 해석 실패는 ok=0.

## 주의

- 데이터에는 작성자 해시를 넣지 않았다. Dataset은 반드시 비공개로 둔다. 공개 노트북으로 올리지 않는다.
- EXAONE은 연구 목적 비상업 라이선스다. 수업 과제에는 쓸 수 있다.

## 모델 비교 결과 (정답 600건, 2026-12-06)

가설 지표가 부정 비율이므로 "부정 검출"을 기준으로 골랐다. 감성 3분류 정확도는 세 모델 모두 0.5 ~ 0.6대다.

| 모델 (프롬프트 v1) | 부정 F1 dev / test | 오탐률 test | 부정 비율 실제 / 예측 (test) | 속도 (T4 1장) |
|---|---|---|---|---|
| Qwen2.5-7B | 0.77 / 0.72 | 0.43 | 0.56 / 0.62 | 4.3건/초 |
| **Qwen2.5-14B** | **0.79 / 0.77** | **0.28** | **0.56 / 0.56** | 2.0건/초 |
| EXAONE-3.5-7.8B | 감성 정확도 0.49 (test)로 제외 | | | |

- 프롬프트 v2(어조와 대상을 따로 묻기)는 범인, 중국 비난은 잘 걸렀지만 부정을 너무 많이 놓쳐(dev 감성 0.54) 쓰지 않는다.
- 전체 실행: Qwen2.5-14B + v1, GPU 2장, 11.2시간에 스스로 멈추고 이어받는다.
- 한계: 감정(분노, 불안, 냉소) 정확도는 0.4대라 감정 비율은 보조 지표로만 쓴다. 정답 자체도 AI 라벨이다 (docs/11).

## 전체 실행 결과 (2026-12-06)

Qwen2.5-14B + v1로 167,050건을 커밋 1회(약 8.7시간)에 끝냈다. 해석 실패 982건(0.6%). 결과 zip은 드라이브 `kaggle/full_out/`. 합치기와 집계, 결과 요약은 [docs/12_llm_labels.md](../docs/12_llm_labels.md).
