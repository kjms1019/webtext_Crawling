# AGENTS.md (ChatGPT, Codex 등 Claude가 아닌 AI용)

이 저장소의 작업 규칙은 `CLAUDE.md`와 같다. 지금은 연구 단계라 **`docs/00_START_HERE.md`를 먼저 읽는다.**

- 데이터는 깃에 없다. 구글 드라이브 `webtext_data`에서 받아 `data/`에 둔다.
- 연구용 파일: `data/processed/docs_labeled.csv`, `data/analysis/*.csv`. 분석 대상은 `in_analysis == "1"`.
- 부정 비율 수준 비교에는 `neg_share`를 쓴다.
- 데이터, `.env`, API 키를 커밋하지 않는다 (공개 저장소).
