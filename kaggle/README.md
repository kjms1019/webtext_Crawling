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
