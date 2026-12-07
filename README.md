# 개인정보 유출 사고의 위기 대응 전략과 온라인 여론 변화 (SCCT 기반)

서강대 「웹 데이터 스크래핑과 텍스트 분석」 기말 팀 프로젝트 저장소.
팀: 준모, 가은, 상운

> **지금은 연구 단계 (2026-12-07~).** 수집, 정제, 라벨링, 기본 집계가 끝났다. [docs/00_START_HERE.md](docs/00_START_HERE.md)부터 읽는다.

## 한 줄 요약

2025년 국내 개인정보 유출 사고 3건(KT, 롯데카드, 쿠팡)에서 기업이 낸 **대응 발표 하나하나**를 SCCT 전략으로 코딩하고, 발표 전후 **실제 온라인 여론**(부정 비율, 분노와 공포, 쟁점, 언급량)이 어떻게 달라졌는지 연결한다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/00_START_HERE.md](docs/00_START_HERE.md) | **연구 단계 시작 안내. 사람과 AI 모두 먼저 읽기** (데이터 받기, 정의, 주의점, 각자 연구하는 법) |
| [docs/01_research_design.md](docs/01_research_design.md) | 연구 목표, 연구 질문, 가설, 분석 방법 |
| [docs/02_crawling_spec.md](docs/02_crawling_spec.md) | **크롤링 원칙과 명세** (범위, 검색어, 수집량, 저장 형식, 윤리) |
| [docs/03_datasets.md](docs/03_datasets.md) | 최종 데이터셋 10개 파일의 구성과 칼럼 |
| [docs/04_codebook.md](docs/04_codebook.md) | 대응 발표 문장 코딩 기준과 점수 계산 |
| [docs/05_role_prompts.md](docs/05_role_prompts.md) | 역할별로 각자 Claude에 붙여 넣을 지시문 |
| [docs/08_C1_nnews.md](docs/08_C1_nnews.md) | C1 뉴스 댓글 수집 결과와 주의점 |
| [docs/09_topic_filter.md](docs/09_topic_filter.md) | **플랫폼 정합성과 공통 주제 필터** (정제 기준, 검증 결과) |
| [docs/10_data_summary.md](docs/10_data_summary.md) | **수합 현황과 기초통계** (스크립트가 만든다) |
| [docs/11_labeling_guide.md](docs/11_labeling_guide.md) | **라벨링 규칙** (정답 표본 600건, 세 사람 분담) |
| [docs/12_llm_labels.md](docs/12_llm_labels.md) | **LLM 전체 라벨링 결과** (167,050건, 부정 비율 두 기준) |
| [docs/13_criteria_references.md](docs/13_criteria_references.md) | **분석 기준과 근거 문헌** (기준마다 논문, 확인 수준, 근거 없는 기준 처리) |
| [docs/14_research_lineages.md](docs/14_research_lineages.md) | **연구 계보별 전처리 차이** (SCCT, 관심 주기, 감정, 토픽, 플랫폼, 전이) |
| [docs/15_hypothesis_results.md](docs/15_hypothesis_results.md) | **가설 1차 검정 결과** (H1 ~ H5, RQ1 ~ RQ3 전부, 기업별 타임라인 그림) |
| [docs/research/](docs/research/) | 각자 연구 노트 (TEMPLATE.md 형식) |
| [config/study.json](config/study.json) | 기업, D0, 기간, 검색어, 수집량. **모든 코드가 이 파일만 읽는다** |

## 역할

| 역할 | 담당 | 할 일 |
|---|---|---|
| C1 | 준모 | 네이버 뉴스 댓글 수집, 공통 설정, 형식 검사, 통합과 정제 |
| C2 + R1 | 상운 | 네이버 블로그 수집, 기업 대응 발표 수집과 1차 코딩, D0 확정 |
| C3 + R2 | 가은 | 보배드림과 유튜브 수집 (뽐뿌, 클리앙 대체), 코드북 확정과 2차 코딩 |

## 시작하기

```bash
git clone https://github.com/kjms1019/webtext_Crawling.git
cd webtext_Crawling
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # TEAM_SALT와 WEBTEXT_DATA_ROOT를 채운다 (SALT는 카톡으로 받음)
```

- 데이터는 **깃에 올리지 않는다.** 준모의 구글 드라이브 공유 폴더 `webtext_data`를 각자 컴퓨터에 동기화하고, 그 경로를 `.env`의 `WEBTEXT_DATA_ROOT`에 적는다.
- 수집한 CSV는 `WEBTEXT_DATA_ROOT/raw/{플랫폼}/`에 저장되고, 올리기 전에 형식 검사를 통과해야 한다.

```bash
set -a; source .env; set +a
.venv/bin/python scripts/validate_raw.py
```

## 폴더

```
config/     study.json (기업, D0, 기간, 검색어, 수집량)
common/     schema.py (공통 칼럼, 닉네임 해시, 작성 시각 변환, 저장)
crawlers/   플랫폼별 수집기 (nnews.py, blog.py, ppomppu.py, clien.py)
scripts/    validate_raw.py (형식 검사), flag_topic.py (주제 표시), merge_docs.py (병합), describe_data.py (기초통계), make_label_sets.py와 label_agreement.py (라벨링), 이후 분류와 집계 스크립트
docs/       연구 설계와 명세
```

드라이브 폴더: [webtext_data](https://drive.google.com/drive/folders/1KTLd_4RC-vgqHWWt0jpKVK-0XDQ5EEDy) (공유받은 사람만 열림). 구조:

```
raw/NNEWS  raw/BLOG  raw/BOBAE  raw/YOUTUBE
events/    response_events.csv, response_sentences.csv, incidents.csv, external_events.csv
processed/ docs.csv, docs_labeled.csv
labels/    gold.csv
analysis/  daily.csv, event_windows.csv, company_summary.csv
```

## 일정

| 단계 | 내용 |
|---|---|
| 준비 | D0 확정, 검색어 확정, 드라이브 공유, 환경 세팅 |
| 파일럿 | 각자 쿠팡 D0 ~ D+7만 수집, 형식 검사, 200건 직접 읽기, 소요 시간 측정 |
| 본 수집 | C1이 가장 오래 걸리므로 가장 먼저 시작 |
| 코딩과 라벨링 | 대응 문장 코딩(R1, R2 따로), 정답 표본 600건 라벨링(셋이 400개씩) |
| 분석과 보고서 | 집계, 가설 검정, 발표 자료 |

## 진행 공유 (매일 밤 카톡 한 줄)

```
[C1] 쿠팡 완료 / KT D+40까지 / 오류: 기사 12건 실패(목록 드라이브) / 내일: KT 마무리
```
