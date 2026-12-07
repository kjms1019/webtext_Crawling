# 최종 데이터셋

원자료 4종, 가공 데이터 3종, 분석용 데이터 3종. 모두 `WEBTEXT_DATA_ROOT`(구글 드라이브) 아래에 둔다.

```
[수집] 각자            [통합과 정제] 준모        [라벨링] 셋이 같이      [집계] 준모
raw/ 원자료       ->   processed/docs.csv   ->   docs_labeled.csv   ->   analysis/daily.csv
events/ 대응 코딩 ->   점수 계산                                         analysis/event_windows.csv
                                                                         analysis/company_summary.csv
```

## A. 원자료

### raw/{PLATFORM}/{COMPANY}_{PLATFORM}.csv

공통 칼럼은 [02_crawling_spec.md](02_crawling_spec.md#저장-형식) 참고.

### events/response_events.csv (R1)

발표 1건이 한 행.

| 칼럼 | 설명 |
|---|---|
| event_id | `KT-E01` 형식 |
| company | KT / LOTTECARD / COUPANG |
| announced_at | KST `YYYY-MM-DD HH:MM` (시각을 모르면 00:00) |
| d_n | D0로부터 며칠째 |
| channel | 보도자료 / 홈페이지 공지 / 앱 공지 / 고객 문자 / 기자회견 / 국회 / SNS |
| speaker | 회사 / 대표 / 그룹 회장 / 기타 |
| title, url, full_text | 제목, 원문 링크, 본문 전문 |
| archive_url | 삭제된 공지를 Wayback Machine으로 찾았으면 그 주소 |

같은 날 같은 채널에서 나온 발표는 하나로 묶는다. 같은 내용이 여러 기사에 인용되면 원문 하나만 남긴다.

### events/response_sentences.csv (R1, R2)

문장 하나가 한 행. 코드 정의는 [04_codebook.md](04_codebook.md).

| 칼럼 | 설명 |
|---|---|
| event_id, sent_no, sentence | |
| coder | R1 / R2 / final |
| attack_accuser, denial, scapegoat | 부인 묶음 (0/1) |
| excuse, justification | 축소 묶음 (0/1) |
| compensation, apology | 재건 묶음 (0/1) |
| reminder, ingratiation, victimage | 보강 묶음 (0/1) |
| corrective | 재발 방지, 시정 (0/1). 4개 묶음과 별도 |
| instructing | 행동 요령 안내 (0/1) |
| comp_type, comp_amount | 보상 종류(현금 / 요금 감면 / 이용권 / 위약금 면제 / 재발급 / 할부 혜택), 금액(원) |

### events/incidents.csv (R1)

기업 1행. incident_id, company, industry, incident_date(실제 침해 시작), detected_date(인지), disclosure_date(최초 공개 = D0), breach_scale, information_type, breach_cause, crisis_type(SCCT 위기 유형), past_incident, penalty(과징금), source_url

### events/external_events.csv (R1)

기업 발표가 아닌 사건. ext_id, date, company(관련 기업, 업계 전체면 ALL), type(정부 조사 결과 / 과징금 / 국회 / 대표 사임 / 소송과 분쟁조정 / 타사 사고), title, url

## B. 가공 데이터

### processed/docs.csv

모든 플랫폼을 합친 정제본. `scripts/merge_docs.py`가 만든다. 행은 지우지 않고 표시만 하며, 분석 대상은 relevant=1, in_window=1, dup_of 빈칸인 행이다. 키는 (company, doc_id). 원자료 칼럼에 다음을 더한다.

| 칼럼 | 설명 |
|---|---|
| unit_id | 판정 단위 글 ID (뉴스는 기사, 블로그와 보배드림은 본글, 유튜브는 영상) |
| d_n | 그 기업 D0로부터 며칠째 |
| in_window | 분석 구간(D-14 ~ D+180) 안이면 1 |
| co_mention | 다른 대상 기업도 언급하면 그 기업 코드 (없으면 빈칸) |
| mentions_skt | SKT를 함께 언급하면 1 (RQ3용) |
| relevant | 주제 필터 통과 1 (아래 topic_flags 기준. 댓글과 답글은 자기 글의 값을 따른다) |
| topic_flag | topic_flags.csv의 표시 |
| is_ad | 광고, 체험단, 협찬, 판매글 1 (topic_flag가 광고 또는 보상후기면 1) |
| dup_of | 같은 플랫폼, 기업 안에서 제목과 50자 이상 본문이 똑같은 앞 글의 doc_id |

### processed/topic_flags.csv

`scripts/flag_topic.py`가 만든다. 네 플랫폼에 같은 기준을 쓴다. 글 하나가 한 행이다 (뉴스는 기사, 블로그와 보배드림은 본글, 유튜브는 영상). 답글은 parent_id를 따라 본글까지 올라가 묶는다. 기준 값은 `config/study.json`의 `topic_filter`, 자세한 판정 순서는 스크립트 머리말.

| 표시 | 뜻 | relevant |
|---|---|---|
| 빈칸 | 주제에 맞음. 제목에 사고 핵심어, 또는 D0 이후 "기업명 + 대응어", 또는 본문에 사고어가 충분, 또는 (커뮤니티) 댓글에 사고어가 충분 | 1 |
| 다른기업 | 제목에 이 기업 이름은 없고 다른 기업 이름이 있음 (예: KT 파일에 걸린 쿠팡 유출 기사) | 0, co_mention에 그 기업 |
| 광고 | 뉴스가 아닌 글 중 판매, 혜택, 후기 제목이고 유출, 보상, 탈퇴 같은 말이 없음 (예: KT 대리점 아이폰 특가) | 0 |
| 보상후기 | 광고 중 본문에서 유출과 보상 쿠폰을 함께 말함 (예: 쿠팡 보상 쿠폰으로 산 화장품 후기) | 0. 보상 전략 반응으로 따로 볼 수 있다 |
| 사고전_무관 | 위에 안 걸린 D0 전 글 (예: 쿠팡 노조 탈퇴, 새벽배송) | 0 |
| 무관 | 위에 안 걸린 D0 이후 글 (블로그, 보배드림, 유튜브) | 0 |
| 확인필요 | 위에 안 걸린 D0 이후 뉴스 기사. 사람이 manual_keep에 1 또는 0을 적는다 | manual_keep |

수집 단계의 필터가 플랫폼마다 달라서(뉴스는 넓은 관련어, 블로그는 좁힌 검색어, 유튜브는 제목의 기업명만) 이 단계에서 같은 기준으로 맞춘다. 원자료는 지우지 않는다. 검증 결과는 [09_topic_filter.md](09_topic_filter.md).

### processed/docs_labeled.csv

docs.csv의 모든 행에 LLM 라벨(Kaggle, Qwen2.5-14B)을 더한 파일. `scripts/merge_labels.py`가 만든다. 라벨링 대상(relevant=1, 분석 구간 안, 중복 아님)이 아닌 행은 라벨 칸이 빈칸이다. 결과 요약은 [12_llm_labels.md](12_llm_labels.md).

| 칼럼 | 값 |
|---|---|
| label_ok | 라벨링 대상 중 LLM 출력을 해석했으면 1, 실패 0 |
| llm_relevant | LLM 판단 관련 1, 관련 없음 0 |
| in_analysis | 분석 대상 1: 라벨링 대상이고 label_ok=1, llm_relevant=1 |
| sentiment, sent_score | 부정 / 중립 / 긍정, -1 / 0 / 1 |
| emotion | 분노 / 불안과 공포 / 불신과 냉소 / 기타 (부정 문서만) |
| issue_blame, issue_comp, issue_fear, issue_churn, issue_lawsuit, issue_apology, issue_external | 책임 추궁, 보상, 불안과 2차 피해, 이탈, 소송, 사과 평가, 외부 비난 (0/1) |

### labels/gold.csv

사람이 붙인 정답 600건. `scripts/label_agreement.py`가 만든다. item_id, 원자료 연결(company, doc_id), assign(공통 / 이름), split(dev 396 / test 204), 사람별 라벨, 최종 라벨(공통 문항은 다수결). 규칙은 [11_labeling_guide.md](11_labeling_guide.md).

## C. 분석용 데이터

### analysis/daily.csv

기업 x 플랫폼(NNEWS, BLOG, BOBAE, YOUTUBE, 합계 ALL) x 날짜(D-14 ~ D+180) 1행. 글이 없는 날도 0으로 채운다. `scripts/aggregate.py`가 세 표를 함께 만든다.

| 칼럼 | 설명 |
|---|---|
| n_labeled | 라벨링한 글 수 (label_ok=1) |
| n_docs, mentions | 분석 대상 글 수 (in_analysis=1). 언급량 |
| n_posts, n_comments | 그중 본글, 댓글과 답글 |
| n_neg, n_pos, n_anger, n_fear, n_distrust, n_issue_* | 개수 |
| neg_ratio, pos_ratio | 부정, 긍정 글 / n_docs |
| neg_share | 부정 글 / n_labeled. LLM이 중립 글을 관련 없음으로 빼는 경향 때문에 neg_ratio는 정답보다 높다. 수준 비교에는 neg_share를 쓴다 ([12_llm_labels.md](12_llm_labels.md)) |
| anger_ratio, fear_ratio, distrust_ratio | 분노, 불안과 공포, 불신과 냉소 / 부정 글 |
| issue_*_ratio | 쟁점 표시 글 / n_docs |
| *_ma7, mentions_ma7 | 그날 포함 앞 7일 합으로 낸 비율, 언급량은 7일 평균 |

### analysis/event_windows.csv

발표 x 플랫폼 1행. **H1 ~ H4는 이 표로 검정한다.**

| 칼럼 | 설명 |
|---|---|
| event_id, company, platform, d_n, announced_at, speaker | 발표일 e의 전 k일은 [e-k, e-1], 후 k일은 [e, e+k-1] |
| deny, diminish, rebuild, bolster, corrective | 발표별 전략 점수 (04_codebook.md 계산식) |
| pre7_*, post7_*, delta7_* | 전후 7일의 하루 평균 언급량(mentions), neg_ratio, neg_share, 분노, 공포, 불신 비율, 쟁점 비율과 차이 (delta = 후 - 전) |
| delta3_*, delta14_* | 전후 3일, 14일 기준 차이 (민감도 확인) |
| n_pre{3,7,14}, n_post{3,7,14} | 전후 분석 대상 글 수 |
| overlap_flag, overlap_with | 전후 7일 안에 같은 기업의 다른 발표나 외부 사건(external_events.csv, 같은 기업이나 ALL)이 있으면 1, 그 ID들 |

### analysis/company_summary.csv

기업 1행. 전략 점수 평균, 일관성(response_company_final.csv), 전체 neg_ratio와 neg_share, 분노 비율, 최고 언급량과 그 날(7일 평균 기준 peak_*, 하루 기준 peak_mentions_day*), 버즈 지속기간(buzz_end10_d_n, buzz_end20_d_n), 재점화 횟수, 1위 쟁점, 이탈 비율, 언급량 반감기, 부정 비율 반감기. 시계열 지표는 플랫폼 합계(ALL)의 7일 이동평균으로 낸다.

- 언급량 기준선(D-14 ~ D-1)은 주제 필터가 사고 전 글을 대부분 거르기 때문에 쿠팡, 롯데카드는 0이다. KT는 9/6 공지 전부터 소액결제 피해 보도가 있어 기준선이 있다.
- 부정 비율 정점은 D0 ~ D+30 안에서 찾는다. 기준선 글이 30건 미만이면 부정 비율 반감기는 빈칸이다 (쿠팡, 롯데카드).
