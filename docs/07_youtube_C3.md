# C3 YouTube 수집 방법 (`YOUTUBE`)

작성일 2026-12-05. 코드: `crawlers/youtube.py`. 값: `config/study.json`의 `quota.YOUTUBE`.
수집 데이터와 API 키는 저장소에 올리지 않는다.

## 원칙

- **YouTube Data API v3만 사용한다.** Selenium은 쓰지 않는다.
- 키는 `.env`의 `YOUTUBE_API_KEY`만 쓰고 요청 헤더로 보낸다. 화면, 로그, 커밋에 남기지 않는다.
- 작성자는 채널 ID를 `author_hash()`로 바꾼 값만 저장한다. 표시 이름, 프로필 URL, 채널 URL은 저장하지 않는다. 본문의 `@멘션`은 `@(사용자)`로 바꾼다.

## 수집 방법

### 1) 영상 검색 (`search.list`)

- 검색어는 기업당 2개: `{기업} 개인정보 유출`, `{기업} 해킹`. **다른 플랫폼의 검색어 6개와 다르다.**
- `type=video, part=snippet, maxResults=50, order=relevance, regionCode=KR, relevanceLanguage=ko`
- 기간 창(D0 기준, 기업당 29창): D-21~D-1 1개, D0~D+7 하루씩 8개, D+8~D+30 3일씩 8개, D+31~D+90 7일씩 9개, D+91~D+180 30일씩 3개
- 창의 KST 날짜 경계를 RFC3339 UTC로 바꿔 `publishedAfter`, `publishedBefore`에 넣는다.
- 한 쪽이 50건이면 다음 쪽을 받는다. 창마다 최대 3쪽.

### 2) 영상 정보와 필터 (`videos.list`)

- 50개씩 `part=snippet,statistics`로 조회한다.
- 제목에 기업명(KT는 `KT`, `kt`, `케이티`)이 없거나 `config`의 제외어가 있으면 뺀다.
- 게시일이 D-21~D+180 밖이면 뺀다.
- **사고 관련어 필터는 수집 단계에서 적용하지 않는다.**

### 3) 댓글 (`commentThreads.list`, `comments.list`)

- `part=snippet,replies, maxResults=100, order=time, textFormat=plainText`, 영상당 최상위 댓글 최대 5,000개
- 스레드에 포함되지 않은 답글은 `comments.list`로 더 받는다. 영상당 추가 호출 최대 200회.
- 댓글 작성일(KST)이 D-21~D+180 밖이면 저장하지 않고 건수를 남긴다.

### 4) 저장

- `raw/YOUTUBE/{COMPANY}_YOUTUBE.csv`, `save_raw()` 사용
- 영상=`post`(제목, 설명), 댓글=`comment`, 답글=`reply`. `src_press`는 채널명, `likes`는 좋아요 수
- API의 UTC `publishedAt`을 KST로 바꾼 뒤 `to_kst()`에 넘긴다.

## 할당량과 이어받기

- 검색은 하루 95회에서 멈춘다. 403 `quotaExceeded`면 저장하고 끝낸다. 429는 5초 쉬고 최대 3번 다시 시도한다.
- 할당량 날짜는 태평양시 자정에 바뀐다 (12월 기준 한국 시간 17:00).
- 검색 결과, 영상 정보, 끝낸 영상은 `logs/`에 저장되어 같은 명령을 다시 실행하면 이어서 돈다. `logs/`는 깃에 올리지 않는다.

## 실행

```bash
pip install -r requirements.txt
python crawlers/youtube.py --company COUPANG --pilot        # D0 ~ D+7
python crawlers/youtube.py --company COUPANG --phase all    # 전체 기간
python scripts/validate_raw.py data/raw/YOUTUBE/COUPANG_YOUTUBE.csv
```

- `TEAM_SALT`와 `YOUTUBE_API_KEY`는 `.env`에서 읽는다.
- `WEBTEXT_DATA_ROOT` 환경변수가 없으면 저장소의 `data/`에 저장한다. 검사를 통과한 뒤 드라이브에 올린다.
- `quota.YOUTUBE.full_companies`에 있는 기업만 실행된다 (쿠팡, KT, 롯데카드).
- `scripts/yt_probe.py`는 호출당 사용량을 확인하는 점검용이다.

## 쿠팡 결과 (2026-12-06 보충 후)

| 항목 | 값 |
|---|---|
| 검색에서 찾은 영상 / 대상 / 필터로 제외 | 2,928 / 1,970 / 958 |
| 영상 / 댓글 / 답글 | 1,970 / 67,574 / 15,826 (85,370행) |
| 검색 호출 | 96회 |
| 기간 밖이라 버린 댓글 | 537 |
| `validate_raw.py` | 통과 |
| **관련 비율** | **72.5%** (무작위 200건 중 145건, 사람이 확인. 기준 90% 미달) |

12/4에 빠졌던 검색 1쪽과 실패 영상 1개는 12/6에 보충했다. 댓글이 막힌 영상 7개는 받을 수 없다.

## KT, 롯데카드 결과 (2026-12-06)

| 항목 | KT | 롯데카드 |
|---|---|---|
| 검색에서 찾은 영상 / 대상 / 필터로 제외 | 2,319 / 1,437 / 882 | 1,150 / 685 / 465 |
| 영상 / 댓글 / 답글 | 1,437 / 29,532 / 7,244 (38,213행) | 685 / 9,237 / 2,078 (12,000행) |
| 검색 호출 | 96회 | 73회 |
| 기간 밖이라 버린 댓글 | 166 | 35 |
| 댓글이 막힌 영상 / 실패 영상 | 20 / 0 | 0 / 1 (`processingFailure`) |
| `validate_raw.py` | 통과 | 통과 |

- KT는 네트워크 오류로 빠진 검색 2건을 17시 이후 보충했다.
- KT, 롯데카드의 관련 비율은 확인하지 않았다.
- 윈도우에서 로그 파일 교체가 잠시 거부되어 한 번 멈춘 적이 있어 `write_json`에 재시도를 넣었다. 이어받기로 복구했다.

## 한계와 쓸 때 주의

- **댓글 단위 정제가 필요하다.** 관련 영상에 달린 곁가지 댓글이 많아, 영상 제목으로 거르는 것만으로는 부족하다.
- 창마다 관련도순 상위 결과만 받으므로 기간 안의 영상 전부가 아니다.
- API가 50건보다 적게 돌려주면 다음 쪽이 있어도 받지 않는다.
- 영상을 받은 뒤에 달린 댓글은 반영되지 않는다.
- YouTube API 서비스 정책에는 가져온 데이터의 보관 기간 제한이 있다. 보관과 인용 전에 약관을 확인한다.
- 창마다 최대 3쪽이라 영상이 많은 창(KT 일부)은 3쪽에서 잘린다.
