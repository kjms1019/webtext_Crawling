# 역할별 Claude 지시문

저장소를 clone한 폴더에서 Claude를 열고, 공통 머리말과 자기 역할 지시문을 함께 붙여 넣는다. Claude는 `CLAUDE.md`를 자동으로 읽는다.

## 공통 머리말

```
이 저장소는 팀 프로젝트용 데이터 수집 저장소야. 먼저 CLAUDE.md, README.md, docs/02_crawling_spec.md,
config/study.json, common/schema.py를 읽고 규칙을 따라줘.
- 기업, D0, 기간, 검색어, 수집량은 config/study.json에서 읽고 코드에 직접 적지 마.
- 저장은 common.schema.save_raw(), 시각 변환은 to_kst(), 닉네임은 author_hash()만 써.
- 로그인 없이 공개된 페이지만 Selenium으로 렌더링해서 읽어. 비공식 내부 API는 직접 호출하지 마.
- 요청 사이 1~2초 쉬고, 중간에 끊겨도 이어서 돌 수 있게 진행 상황을 파일로 저장해.
- 먼저 쿠팡(COUPANG)의 D0 ~ D0+7일만 파일럿으로 돌리고, 건수, 소요 시간, 빈칸 비율을 보고해줘.
  그다음 scripts/validate_raw.py를 통과하는지 확인해.
- 수집기는 crawlers/ 아래 한 파일로 만들고, --company, --start, --end, --pilot 옵션을 넣어줘.
```

## C1 네이버 뉴스 댓글 (준모)

```
플랫폼 코드 NNEWS. 파일은 crawlers/nnews.py.
1) 기업, 날짜마다 네이버 뉴스 검색에서 기간을 그날 하루로 걸고 관련도순으로 검색해.
   검색어는 common.schema.queries(company). 주소가 n.news.naver.com인 기사만 골라.
   D+30까지 하루 10개, 그 뒤는 하루 3개 (config quota.NNEWS). 같은 기사는 한 번만.
2) 기사 댓글 페이지를 열어 최신순으로 "더보기"를 눌러가며 댓글을 모아. 기사당 1,000개에서 멈춰.
   삭제된 댓글, 클린봇이 가린 댓글은 빼.
3) 댓글은 doc_type=comment, parent_id=기사 doc_id(NNEWS_{언론사ID}_{기사ID}).
   기사 정보는 src_title, src_press, src_published_at, src_comment_total에.
4) 나중에 날짜 목록 파일(대응 발표 전후 7일)을 주면 그 날짜만 하루 10개로 추가 수집하는 --dates 옵션도 만들어줘.
```

## C2 네이버 블로그 (상운)

```
플랫폼 코드 BLOG. 파일은 crawlers/blog.py.
1) 기업, 날짜마다 네이버 블로그 검색에서 기간을 그날 하루로 걸고 관련도순으로 검색해.
   검색어는 common.schema.queries(company). 하루 최대 100개 글 (config quota.BLOG).
   여러 검색어에서 같은 글이 나오면 한 번만 저장하고 query에는 처음 찾은 검색어를 넣어.
2) 글을 열어 본문을 읽어. 본문은 iframe(mainFrame) 안에 있으니 전환해서 읽어.
3) doc_type=post. 공감 수는 likes, 댓글 수는 n_replies. 블로그 이름은 저장하지 말고 author_hash만.
4) 광고나 체험단 글도 지우지 말고 그대로 저장해 (정제는 나중에 한 번에 함).
```

## C3 뽐뿌, 클리앙 (가은)

> 처음 지시문이다. 이후 보배드림(BOBAE)과 유튜브(YOUTUBE)로 바뀌었다. docs/06, 07 참고.

```
플랫폼 코드 PPOMPPU, CLIEN. 파일은 crawlers/ppomppu.py, crawlers/clien.py.
1) 각 사이트의 자체 검색에서 검색어(common.schema.queries)마다 최신순으로 내려가며 기간 안의 글을 모아.
   기간보다 오래된 글이 나오면 그 검색어는 멈춰.
2) 글을 열어 본문(doc_type=post)과 댓글(doc_type=comment, parent_id=글 doc_id)을 모두 저장해.
   대댓글은 doc_type=reply, parent_id=상위 댓글 doc_id.
3) 게시판 이름은 src_press에 넣어.
4) 뽐뿌는 EUC-KR 인코딩이라 디코딩에 주의해.
```

## R1 대응 발표 수집 (상운)

```
docs/03_datasets.md의 events/ 파일 4개를 만들어. 크롤링보다 자료 찾기와 정리가 중심이야.
1) 기업별 D-14 ~ D+180 기간의 공식 대응 발표를 모아:
   기업 뉴스룸과 보도자료, 홈페이지와 앱 공지, 대표 사과문, 기자회견 발언(기사 인용), 국회 발언, 공식 SNS.
   삭제된 공지는 Wayback Machine에서 찾아 archive_url에 남겨.
2) response_events.csv를 만들고, 본문을 kss로 문장 분리해서 response_sentences.csv 틀을 만들어줘.
   코딩 칼럼은 비워 두고, 코딩은 사람이 docs/04_codebook.md 기준으로 해.
3) incidents.csv에 공식 공지 기준 최초 공개일을 확정해 넣고, config/study.json의 d0와 d0_status를 고쳐줘.
4) external_events.csv에 정부 조사 결과, 과징금, 국회, 대표 사임, 소송, 다른 기업 사고를 날짜순으로 정리해.
```
