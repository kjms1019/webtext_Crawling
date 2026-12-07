# 이 저장소에서 일하는 Claude에게

## 지금은 연구 단계다 (2026-12-07부터)

수집, 정제, 라벨링, 기본 집계는 끝났다. **먼저 `docs/00_START_HERE.md`를 읽는다.** 그다음 `docs/01_research_design.md`, `docs/14_research_lineages.md`, `docs/13_criteria_references.md`.

- 연구용 데이터는 `processed/docs_labeled.csv`와 `analysis/`다. 분석 대상은 `in_analysis == "1"`.
- 부정 비율 수준 비교에는 `neg_share`를 쓴다 (`neg_ratio`는 LLM 치우침으로 높게 나온다).
- 각자 코드는 `research/{이름}/`, 노트는 `docs/research/{이름}.md`, 브랜치는 `research/{이름}`. 공통 스크립트와 공통 정의는 혼자 바꾸지 않는다.

아래는 수집 단계 규칙이다. 데이터를 다시 모을 때 지킨다.

이 저장소는 팀원 셋이 각자 Claude로 데이터를 나눠 수집하는 프로젝트다. 셋의 결과가 그대로 합쳐져야 하므로 아래 규칙을 반드시 지킨다.

## 먼저 읽을 것

- `README.md`, `docs/02_crawling_spec.md`, `config/study.json`
- 맡은 역할의 지시문: `docs/05_role_prompts.md`

## 반드시 지킬 것

- 기업, D0, 기간, 검색어, 수집량은 `config/study.json`에서 읽는다. 코드에 직접 적지 않는다.
- 저장은 `common/schema.py`의 `save_raw()`를 쓰고 칼럼 이름과 순서(`RAW_COLUMNS`)를 바꾸지 않는다.
- 작성 시각은 `to_kst()`로 KST `YYYY-MM-DD HH:MM`으로 바꾼다.
- 닉네임은 `author_hash()`로만 저장한다. 닉네임 원문, 프로필 링크, 이메일은 어디에도 저장하지 않는다.
- 로그인 없이 공개된 페이지만 Selenium으로 렌더링해 읽는다. 사이트의 비공식 내부 API를 직접 호출하지 않는다. 로그인이 필요한 곳(블라인드, 회원 전용 카페 글)은 수집하지 않는다.
- 요청 사이 1~2초 쉰다(`config/study.json`의 politeness).
- 중간에 끊겨도 이어서 돌 수 있게 진행 상황을 저장한다.
- 수집이 끝나면 `scripts/validate_raw.py`를 통과시킨 뒤 드라이브에 올린다.

## 깃에 올리면 안 되는 것 (공개 저장소)

- 수집한 데이터(CSV, 엑셀, 피클), `.env`, `TEAM_SALT` 값, API 키, 크롬 프로필 폴더
- 데이터는 `WEBTEXT_DATA_ROOT`(구글 드라이브 동기화 폴더)에만 둔다.

## 바꾸고 싶을 때

공통 설정이나 칼럼을 바꿔야 하면 혼자 바꾸지 말고 팀에 먼저 알린다. 바꾼 뒤에는 `config/study.json`이나 `common/schema.py`를 커밋하고 카톡에 공지한다.
