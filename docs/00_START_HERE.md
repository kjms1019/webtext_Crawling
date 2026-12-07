# 00. 연구 단계 시작 안내 (사람과 AI 모두 먼저 읽기)

2026-12-07부터 데이터 수집과 전처리, 라벨링, 기본 집계가 끝나고 **연구 단계**에 들어간다. 세 연구자(준모, 상운, 가은)가 각자 연구를 진행하고 나중에 합친다. 각자 쓰는 Claude나 ChatGPT에게 이 문서를 먼저 읽힌다.

- 발표: 12/14 (영어 PPT 15 ~ 30장, 15분 + 질의 5분, 수업 전 업로드). 최종 보고서: 12/22. 동료 평가: 12/24 16시.
- 저장소: https://github.com/kjms1019/webtext_Crawling (공개 저장소, main 브랜치)
- 데이터: 구글 드라이브 공유 폴더 `webtext_data` (깃에는 데이터가 없다)

## 1. 지금까지 된 것

| 단계 | 결과 | 문서 |
|---|---|---|
| 수집 | 네이버 뉴스 댓글(준모), 블로그(상운), 보배드림과 유튜브(가은). 원자료 203,894행 | 02, 07, 08 |
| 대응 발표 코딩 | KT 21, 롯데카드 7, 쿠팡 13개 발표의 SCCT 전략 점수 (상운 R1, 가은 R2) | 04 |
| D0 확정 | KT 2025-09-06, 롯데카드 2025-09-01, 쿠팡 2025-11-20. 분석 구간 D-14 ~ D+180 | 01 |
| 정제 | 공통 주제 필터, 광고 표시, 중복 표시 → processed/docs.csv. 라벨링 대상 167,050행 | 09, 10 |
| 정답 표본 | 600건(dev 396, test 204), 세 몫 모두 AI 라벨, 공통 60건 Krippendorff α | 11 |
| 전체 라벨링 | Kaggle에서 Qwen2.5-14B로 167,050건 → processed/docs_labeled.csv. 분석 대상 113,826건 | 12 |
| 기본 집계 | analysis/daily.csv, event_windows.csv, company_summary.csv | 03, 12 |
| 기준과 근거 | 전처리, 라벨링, 집계 기준마다 근거 문헌 | 13 |
| 연구 계보 | 계보별로 바뀌는 전처리 | 14 |
| 가설 1차 검정 | 01 문서의 H1 ~ H5, 기업 비교 명제, RQ1 ~ RQ3 전부를 한 번 돌린 결과 (scripts/test_hypotheses.py) | 15 |
| 기여와 근거 | 보고서 중심 주장과 기존 연구 대비 기여 3가지, 선행연구 원문 확인 | 16 |
| 결과 종합 | 공통 검정, 상운(A ~ D), 가은(E, F), 기여 근거를 모은 보고서 뼈대. **합칠 때 이것부터** | 17 |
| 쉬운 요약과 보고서 흐름 | 쉬운 말 요약, H5 중심 보고서 흐름, 지지되지 않은 가설을 쓰는 법. **처음 보는 사람은 이것부터** | 18 |
| 발표와 보고서 흐름 | 12/14 발표용 영어 PPT 슬라이드 단위 개요, AI 사용 기재, 새로 만들 것, 일정 | 19 |

## 2. 데이터 받기

드라이브 `webtext_data`를 컴퓨터에 동기화하거나(구글 드라이브 데스크톱), 아래 파일만 내려받아 저장소의 `data/` 아래 같은 경로에 둔다. 동기화했다면 `.env`의 `WEBTEXT_DATA_ROOT`에 그 폴더 경로를 적는다.

| 파일 | 크기 | 행 | 내용 |
|---|---|---|---|
| processed/docs_labeled.csv | 204MB | 203,894 | **연구용 본 파일.** 모든 글과 댓글 + 정제 표시 + LLM 라벨 |
| analysis/daily.csv | 0.6MB | 2,925 | 기업 x 플랫폼(+ALL) x 날짜 집계 |
| analysis/event_windows.csv | 0.1MB | 205 | 발표 x 플랫폼(+ALL) 전후 3, 7, 14일 비교 |
| analysis/company_summary.csv | 1KB | 3 | 기업 요약 (정점, 버즈 지속기간, 반감기) |
| events/★response_scores_summary_final.csv | | 41 | 발표별 전략 점수 (부인, 축소, 재건, 보강, 재발 방지) |
| events/★response_company_final.csv | | 3 | 기업별 전략 점수와 일관성 |
| events/external_events.csv | | 23 | 외부 사건 (정부 조사, 국회, 대표 사임, 과징금) |
| events/response_events.csv | | 41 | 발표 원문과 날짜 |
| labels/gold.csv | | 600 | 정답 표본 (분류기 검증용) |

집계를 다시 만들려면 `python scripts/aggregate.py` (docs_labeled.csv와 events/가 있으면 된다).

## 3. 꼭 알아야 할 정의

```python
import pandas as pd
d = pd.read_csv("data/processed/docs_labeled.csv", dtype=str, keep_default_na=False)
a = d[d["in_analysis"] == "1"]          # 분석 대상 113,826건
lab = d[d["label_ok"] == "1"]            # 라벨링한 글 166,068건 (neg_share의 분모)
```

| 칸 | 뜻 |
|---|---|
| company | KT, LOTTECARD, COUPANG |
| platform | NNEWS(뉴스 댓글), BLOG, BOBAE(보배드림), YOUTUBE |
| doc_type | post(본글), comment, reply |
| d_n | 그 기업 D0로부터 며칠째 (-14 ~ 180이 분석 구간) |
| unit_id | 댓글이 달린 기사, 영상, 본글 ID |
| relevant, topic_flag | 주제 필터 결과. topic_flag가 "다른기업", "광고" 등이면 relevant=0 |
| dup_of | 중복이면 앞 글의 doc_id |
| label_ok | LLM 출력을 해석했으면 1 (실패 982건은 0) |
| llm_relevant | LLM이 사고와 관련 있다고 보면 1 |
| in_analysis | 분석 대상 1 (relevant=1, 구간 안, 중복 아님, label_ok=1, llm_relevant=1) |
| sentiment | 부정, 중립, 긍정 |
| emotion | 분노, 불안과 공포, 불신과 냉소, 기타 (부정 글만) |
| issue_* | 쟁점 0/1: blame 책임 추궁, comp 보상, fear 불안과 2차 피해, churn 이탈, lawsuit 소송, apology 사과 평가, external 외부 비난 |
| co_mention, mentions_skt | 다른 대상 기업 언급, SKT 언급 |

키는 (company, doc_id)다. 같은 doc_id가 두 기업에 다 있는 경우가 2,885건 있다 (두 기업을 다룬 기사의 댓글). 세 기업을 합칠 때는 doc_id로 한 번만 센다.

## 4. 반드시 알고 쓸 주의점

1. **부정 비율은 두 가지다.** neg_ratio(분석 대상 중 부정)는 정답보다 높게 나온다(test 0.57 대 0.71). LLM이 중립 글을 "관련 없음"으로 빼기 때문이다. neg_share(라벨링한 글 전체 중 부정)는 정답과 거의 같다(0.557 대 0.557). **수준 비교는 neg_share, 전후 차이는 둘 다 보고.**
2. **감정 라벨은 정확도 0.4대.** 보조 지표로만 쓰거나 재라벨링한다 (14 문서 C).
3. **정답 자체가 AI 라벨이다.** 사람 정답이 없다는 점을 연구 한계로 적는다.
4. **발표가 몰려 있다.** 발표 41개 중 39개가 전후 7일 안에 다른 발표나 외부 사건과 겹친다 (overlap_flag). 발표 하나의 효과로 단정하지 않는다.
5. **사고 전 기준선이 약하다.** 쿠팡, 롯데카드는 사고 전 관련 글이 거의 없다. 롯데카드는 D-6부터 수집됐다.
6. **유튜브 비중이 크다.** 분석 대상의 약 62%. 합계(ALL) 지표는 유튜브 모양을 따른다.
7. **보배드림은 소량.** KT 290, 롯데카드 123건.
8. **인과가 아니라 관련성.** 사건이 3건이다. 가설은 수집 전에 고정했고 결과를 보고 바꾸지 않는다 (01 문서).

## 5. 각자 연구하는 방법

1. **계보 고르기:** [14_research_lineages.md](14_research_lineages.md)의 A ~ G 중 무엇을 이을지 정하고 팀 카톡에 알린다. 겹쳐도 되지만 같은 가설을 둘이 하지 않게 한다.
2. **브랜치:** `research/{이름}` (예: `research/sangun`). main에 바로 올리지 않는다.
3. **코드:** `research/{이름}/` 폴더에 둔다. 공통 스크립트(scripts/)는 고치지 않는다. 고쳐야 하면 카톡에 먼저 알린다.
4. **결과 데이터:** CSV는 깃에 올리지 않는다(.gitignore가 막는다). 드라이브 `analysis/{이름}/`에 올린다. 그림(png)은 `research/{이름}/figures/`에 올려도 된다.
5. **연구 노트:** `docs/research/{이름}.md`에 [TEMPLATE.md](research/TEMPLATE.md) 형식으로 쓴다. 합칠 때 이 노트를 그대로 보고서 장으로 옮긴다.
6. **분석 대상을 바꾸면:** 새 칸 이름을 붙이고(예: in_analysis_B), 무엇을 왜 바꿨는지 노트와 14 문서에 적는다.
7. **합치기:** 각자 PR을 올리면 준모가 main에 합치고 보고서 초안에 모은다.

## 6. 하지 말 것

- 데이터, .env, TEAM_SALT, API 키를 깃에 올리기 (공개 저장소)
- author_hash나 원문을 보고서에 사람을 특정할 수 있게 인용하기. 댓글 인용은 짧게, 출처는 "플랫폼, 날짜"까지만
- 검증 안 된 문헌을 확정처럼 인용하기. 13 문서의 "확인 수준"을 보고, 초록만 확인된 문헌은 원문 쪽수를 확인한 뒤 인용
- in_analysis, neg_share 같은 공통 정의를 혼자 바꾸기

## 7. AI에게 줄 첫 지시 예시

> 이 저장소는 개인정보 유출 사고(KT, 롯데카드, 쿠팡)의 위기 대응과 온라인 여론을 다루는 팀 연구다. docs/00_START_HERE.md, docs/01_research_design.md, docs/14_research_lineages.md, docs/13_criteria_references.md를 먼저 읽어라. 나는 계보 ○○를 맡았다. 데이터는 data/processed/docs_labeled.csv와 data/analysis/에 있다. 코드는 research/{이름}/에, 노트는 docs/research/{이름}.md에 쓰고, 공통 정의(in_analysis, neg_share)는 바꾸지 마라. 부정 비율 수준 비교에는 neg_share를 써라.
