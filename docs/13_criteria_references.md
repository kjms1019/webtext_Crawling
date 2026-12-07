# 13. 분석 기준과 근거 문헌

보고서 방법 장에 쓸 수 있도록, 전처리, 라벨링, 집계에서 정한 기준마다 근거 문헌을 붙인다. 2026-12-07에 서지와 내용을 직접 확인했다. 확인 수준은 세 가지로 적는다.

- **원문**: 논문 원문에서 해당 문장을 확인했다.
- **초록**: 출판사, KCI, arXiv 등의 초록이나 서지 페이지로 확인했다. 인용 전에 원문의 해당 쪽을 한 번 더 본다.
- **근거 없음**: 맞는 선행 기준을 찾지 못했다. 연구자가 정한 조작적 기준이라고 밝히고 민감도 분석으로 보완한다.

## 1. 수집과 전처리

| 기준 | 우리 연구 | 근거 | 확인 |
|---|---|---|---|
| 사건 기준일 D0 = 최초 공개일 | 기업 공지 또는 최초 보도일 (events/incidents.csv) | 한민수, 민진영(2024)은 사건 보도일(D)을 기준일로 둔다. 서승우 외(2024)도 사건 발생 직후를 기준으로 수집했다 | 원문 / 초록 |
| 키워드로 모은 뒤 주제 필터로 거르기 | 수집어로 넓게 모으고 topic_flags로 관련 글만 남김 (09_topic_filter.md) | King, Lam, Roberts(2017): 키워드 선택이 이후 분석의 타당성을 좌우하며, 사람이 후보어의 관련성을 판단하는 컴퓨터 보조 방식이 낫다. 한민수, 민진영(2024)도 키워드 검색 뒤 사건과 관계없는 기사를 사람이 뺐다 | 초록 / 원문 |
| 광고, 체험단 글 제외 | 판매, 혜택, 후기 제목 + 사고어 없음 → 광고 | Chang et al.(2016): 네이버 외식 블로그의 광고 글은 실제 리뷰처럼 보이지만 분석에서 걸러야 하며, 광고 글의 공통 특징으로 자동 분류할 수 있다 | 초록 |
| 중복 글 제거 | 같은 플랫폼, 기업 안에서 제목과 50자 이상 본문이 같으면 dup_of | Mu et al.(2024): 키워드로 모은 소셜미디어 자료일수록 중복이 많고, 중복을 두면 성능이 부풀고 라벨이 어긋난다. 한민수, 민진영(2024)도 중복 댓글을 뺐다 (28,156건 → 24,955건) | 원문 |
| 전처리 선택이 결과를 바꿀 수 있음 | 기준을 바꾼 결과도 함께 보고 | Denny, Spirling(2018): 전처리 선택에 따라 결론이 달라질 수 있으니 여러 전처리에서 결과가 유지되는지 확인해야 한다 | 초록 |

## 2. 라벨링

| 기준 | 우리 연구 | 근거 | 확인 |
|---|---|---|---|
| LLM으로 라벨링 | Qwen2.5-14B, 사전 예시를 준 프롬프트 | Gilardi, Alizadeh, Kubli(2023): ChatGPT 제로샷 라벨이 크라우드 워커보다 평균 약 25%p 정확했다. Törnberg(2024): GPT-4가 전문가 코더와 지도학습 분류기보다 나았다. Ziems et al.(2024): 분류 과제에서는 사람과 상당한 일치도를 보이나 사람과 함께 써야 한다 | 초록 |
| 정답 표본으로 검증 | 600건(dev 396, test 204)으로 모델과 프롬프트를 고르고 test 점수 보고 | Pangakis, Wolken, Fasching(2023): LLM 라벨 품질은 자료와 과제마다 크게 달라서 과제마다 사람 라벨로 검증해야 한다 | 초록 |
| 일치도 지표와 기준 | Krippendorff α, 0.80 이상 확정, 0.667 이상 잠정 | Hayes, Krippendorff(2007): α를 표준 신뢰도 지표로 제안. 기준값 0.800과 0.667은 Krippendorff(2004) Content Analysis 2판 11장 | 원문 / 초록 (2004년 책은 쪽 확인 필요) |
| 감정 범주(분노, 불안과 공포 등) | 분노, 불안과 공포, 불신과 냉소, 기타 | Jin, Pang, Cameron(2012) ICM 모형: 위기에서 공중이 느끼는 주된 감정은 불안이고, 위기 유형에 따라 분노, 슬픔 등이 뒤따른다. 한민수, 민진영(2024)은 분노, 놀람, 공포, 혐오, 슬픔 비율을 썼다 | 초록 / 원문 |
| 비율은 글 수 대비 | 부정 글 / 전체 글, 감정 글 / 부정 글 | 한민수, 민진영(2024): 사건 전체 댓글 중 각 감정으로 분류된 댓글 비율을 지표로 썼다 | 원문 |
| neg_share (관련 없음을 부정 아님으로 셈) | 분류기 치우침 보정 (12_llm_labels.md) | Hopkins, King(2010): 개별 문서 정확도가 높아도 분류해서 세는 방식은 비율 추정에 큰 편향을 낼 수 있다. Egami et al.(2023): 80 ~ 90% 정확한 LLM 라벨도 그대로 쓰면 하위 분석에 편향이 생기며, 정답 표본으로 보정해야 한다 | 초록 |
| 입력 글자 수 제한 | 블로그 앞 500자, 나머지 앞 400자 | Sun et al.(2019): 긴 글은 잘라서 분류하며, 핵심 정보는 글의 앞과 끝에 있다(앞+끝이 가장 좋았음). 우리는 앞부분만 썼으므로 한계로 적는다 | 초록 |

## 3. 집계와 검정

| 기준 | 우리 연구 | 근거 | 확인 |
|---|---|---|---|
| 발표 전후 7일 비교 | 전 [e-7, e-1], 후 [e, e+6] | 한민수, 민진영(2024): 보도일(D)부터 D+6까지 7일간 댓글을 수집했다. 서승우 외(2024): 사건 직후 일주일간의 블로그 글을 분석했다 | 원문 / 초록 |
| 3일, 14일로 민감도 확인 | delta3, delta14 | Denny, Spirling(2018)의 민감도 확인 원칙. 사건 연구는 일별 자료에서 짧은 사건 구간을 쓴다(MacKinlay 1997) | 초록 |
| 사건 전 구간을 기준선으로 | D-14 ~ D-1 | MacKinlay(1997): 사건 구간 앞의 기간을 추정(기준) 구간으로 쓰는 것이 일반적이다. 길이 14일은 근거 없음 | 초록 / 근거 없음 |
| 단절 시계열(ITS) | 추세 + 발표 직후 수준 변화 + 기울기 변화 + 외부 사건 + 요일 | Wagner et al.(2002), Bernal, Cummins, Gasparrini(2017): 분절 회귀, 자기상관, 계절성(요일), 시간에 따라 변하는 교란 요인(외부 사건) 처리 | 초록 |
| 겹친 사건 표시 | overlap_flag (전후 7일 안의 다른 발표, 외부 사건) | Bernal et al.(2017)의 시간 변동 교란 요인. Barkemeyer et al.(2020): 사건이 가까이 몰리면 관심이 서로 부풀려진다(hype effect) | 초록 |
| 버즈 지속기간 | 정점 뒤 7일 평균 언급량이 정점의 10%(20%) 아래로 처음 내려간 날 | 김보라, 김우희, 정윤혁(2017): 기업 위기 대응(수용적, 방어적, 빠른, 느린)별 트위터 버즈 지속기간을 비교했다. 10%, 20% 값 자체는 근거 없음 | 초록 / 근거 없음 |
| 관심의 감소 | 언급량 반감기 (정점 초과분이 절반이 되기까지) | Barkemeyer et al.(2020): 최근 스캔들일수록 정점이 높고 감소가 가파르다. Candia et al.(2019): 집단 관심은 빠른 감소와 느린 감소의 두 단계(이중 지수)로 줄어든다. Lehmann et al.(2012): 관심 급등은 정점 전후 모양에 따라 몇 가지 유형으로 나뉜다 | 초록 |
| 재점화 | 버즈 종료 뒤 정점의 30% 이상으로 다시 오름 | Kuipers, Schönheit(2022)의 사례 비교 틀. 30% 값은 근거 없음 | 초록 / 근거 없음 |
| 최소 글 수 | 부정 비율 정점과 반감기는 7일 합 30건 이상만 | 한민수, 민진영(2024)은 댓글 5개 미만 사건을 뺐다. 30건 값은 근거 없음 | 원문 / 근거 없음 |
| 부정 비율 정점 탐색 범위 | D0 ~ D+30 | 근거 없음 | |

## 근거를 찾지 못한 기준과 보고서 처리

| 기준 | 처리 |
|---|---|
| 기준선 14일 | 연구자 설정. 쿠팡, 롯데카드는 사고 전 관련 글이 거의 없어 기준선이 0에 가깝다고 함께 적는다 |
| 버즈 종료 10%, 20% | 두 값을 모두 보고하고 결론이 같은지 적는다 (이미 두 값 모두 계산) |
| 재점화 30% | 20%, 40%로 바꿔도 횟수가 같은지 민감도 확인 |
| 최소 30건, 정점 탐색 D+30 | 탐색 지표라고 밝히고 본 검정(H1 ~ H4)에는 쓰지 않는다 |
| 글자 수 제한 | 비용과 처리 시간 제약이라고 밝힌다. 블로그는 앞 500자만 봤다는 한계 |

## 참고문헌 (이 문서에서 새로 쓴 것)

기존 문헌(Coombs, Kuipers & Schönheit, 한민수, 민진영, 서승우 외, 김보라 외 등)은 [01_research_design.md](01_research_design.md) 참고문헌에 있다.


- Barkemeyer, R., Faugère, C., Gergaud, O., & Preuss, L. (2020). Media attention to large-scale corporate scandals: Hype and boredom in the age of social media. Journal of Business Research, 109, 385-398.
- Bernal, J. L., Cummins, S., & Gasparrini, A. (2017). Interrupted time series regression for the evaluation of public health interventions: A tutorial. International Journal of Epidemiology, 46(1), 348-355. (2020년 정정문 IJE 50(3), 1045에서 회귀식 표기를 고침)
- Candia, C., Jara-Figueroa, C., Rodriguez-Sickert, C., Barabási, A.-L., & Hidalgo, C. A. (2019). The universal decay of collective memory and attention. Nature Human Behaviour, 3, 82-91.
- Denny, M. J., & Spirling, A. (2018). Text preprocessing for unsupervised learning: Why it matters, when it misleads, and what to do about it. Political Analysis, 26(2), 168-189.
- Egami, N., Hinck, M., Stewart, B. M., & Wei, H. (2023). Using imperfect surrogates for downstream inference: Design-based supervised learning for social science applications of large language models. NeurIPS 2023.
- Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. PNAS, 120(30), e2305016120.
- Hopkins, D. J., & King, G. (2010). A method of automated nonparametric content analysis for social science. American Journal of Political Science, 54(1), 229-247.
- Jin, Y., Pang, A., & Cameron, G. T. (2012). Toward a publics-driven, emotion-based conceptualization in crisis communication: Unearthing dominant emotions in multi-staged testing of the Integrated Crisis Mapping (ICM) model. Journal of Public Relations Research, 24(3), 266-298.
- King, G., Lam, P., & Roberts, M. E. (2017). Computer-assisted keyword and document set discovery from unstructured text. American Journal of Political Science, 61(4), 971-988.
- Krippendorff, K. (2004). Content analysis: An introduction to its methodology (2nd ed.). Sage. (11장 Reliability)
- Lehmann, J., Gonçalves, B., Ramasco, J. J., & Cattuto, C. (2012). Dynamical classes of collective attention in Twitter. Proceedings of WWW 2012, 251-260.
- MacKinlay, A. C. (1997). Event studies in economics and finance. Journal of Economic Literature, 35(1), 13-39.
- Mu, Y., Jin, M., Song, X., & Aletras, N. (2024). Enhancing data quality through simple de-duplication: Navigating responsible computational social science research. Proceedings of EMNLP 2024, 12477-12492.
- Pangakis, N., Wolken, S., & Fasching, N. (2023). Automated annotation with generative AI requires validation. arXiv:2306.00176.
- Sun, C., Qiu, X., Xu, Y., & Huang, X. (2019). How to fine-tune BERT for text classification? CCL 2019. arXiv:1905.05583.
- Törnberg, P. (2024). Large language models outperform expert coders and supervised classifiers at annotating political social media messages. Social Science Computer Review. (2023 arXiv:2304.06588의 확장판)
- Wagner, A. K., Soumerai, S. B., Zhang, F., & Ross-Degnan, D. (2002). Segmented regression analysis of interrupted time series studies in medication use research. Journal of Clinical Pharmacy and Therapeutics, 27(4), 299-309.
- Ziems, C., Held, W., Shaikh, O., Chen, J., Zhang, Z., & Yang, D. (2024). Can large language models transform computational social science? Computational Linguistics, 50(1), 237-291.
- Chang, J.-Y., Lee, B.-J., Cho, S.-J., Han, D.-H., & Lee, K.-H. (2016). 기계학습기법을 이용한 광고 외식 블로그의 자동분류 (Automatic classification of advertising restaurant blogs using machine learning techniques). 한국인터넷방송통신학회논문지, 16(2), 55-62. (저자 한글 표기는 KCI에서 확인)
