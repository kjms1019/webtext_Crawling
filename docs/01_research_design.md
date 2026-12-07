# 연구 설계

## 연구 목표

기업의 개인정보 유출 사고 대응 전략을 SCCT(Coombs, 2007)에 따라 분류하고, 실제 온라인 여론 데이터로 대응 전략의 구성과 시점이 소비자의 부정 여론, 감정, 쟁점, 관심 변화와 어떤 관계가 있는지 실증한다.

궁극적 질문: 기업이 생각하는 효과적인 위기 대응과 소비자가 실제로 받아들이는 효과적인 위기 대응은 일치하는가?

## 연구 질문

해킹으로 인한 유출 사고에서 기업이 낸 대응 발표의 전략 구성(사과, 보상, 시정, 방어)은 발표 이후 온라인 여론의 부정 비율, 감정 구성, 쟁점, 관심 감소와 어떻게 관련되는가?

## 선행연구 대비 기여

| 선행연구의 한계 | 우리 연구 |
|---|---|
| 대응 효과를 가상 시나리오 실험이나 주가로만 봄 (Nikkhah & Grover 2022, Li et al. 2025) | 실제 소비자가 쓴 글로 봄 |
| 대응 전략을 언론 기사 프레임으로 평가함 (Kuipers & Schönheit 2022) | 언론이 아니라 소비자 여론으로 평가함 |
| 여론 연구가 단일 사건이고 대응과 연결하지 않음 (박정연, 서혜선 2025. 한민수, 민진영 2024) | 3개 사건의 발표 시점과 여론을 연결함 |
| 전략 조합을 발표문에서만 셈 (Jechle et al. 2025) | 조합별 실제 반응을 비교함 |
| 사과 효과가 연구마다 엇갈림 | 경쟁 가설로 검증함 |

## 분석 대상

| 기업 | 사고 | D0 | 비고 |
|---|---|---|---|
| KT | 펨토셀 경유 무단 소액결제, 가입자 식별정보 유출 | 2025-09-06 | 9/6 홈페이지 공지. 9/9 보도 확산, 9/11 대표 기자간담회 사과 |
| 롯데카드 | 온라인 결제 서버 해킹, 약 297만 명 정보 유출 | 2025-09-01 | 9/18 규모 발표와 대표 사과. 2014년 유출 이력 |
| 쿠팡 | 약 3,370만 계정 정보 노출 | 2025-11-20 | 처음 약 4,500계정으로 공지했다가 11/29 확대 |

D0는 기업이 사고를 처음 공개한 날이다. R1(상운)이 공식 공지로 확정했다 (`events/incidents.csv`의 disclosure_date, 2026-12-05). KT와 롯데카드는 같은 시기에 터져 함께 언급되는 글이 많으므로 `co_mention`으로 따로 표시한다.

SKT는 팀 합의로 제외했다. 다만 SKT는 같은 해 첫 사고라서, 후속 사고 글 안에서 SKT가 언급되는 정도는 전이 분석(RQ3)에 참고로 쓸 수 있다.

## 이론 틀

Coombs(2007)의 구조인 위기 책임, 대응 전략, 이해관계자 반응을 그대로 따른다.

| SCCT 개념 | 우리 변수 | 측정 |
|---|---|---|
| 위기 유형(책임 귀속) | 사고 원인, 공개 지연 일수 | 정부 조사 결과, 보도 |
| 위기 이력 | 과거 유출 여부 | 보도 |
| 사전 평판 | 사고 전 14일 부정 비율(기준선) | 우리 데이터 |
| 대응 전략 | 발표별 전략 점수(부인, 축소, 재건, 보강), 재발 방지, 일관성 | 발표문 문장 코딩 |
| 이해관계자 반응 | 부정 비율, 분노와 공포 비율, 쟁점 비율, 언급량 | 게시글과 댓글 |

해킹은 SCCT에서 피해자형 위기라 정보 제공만으로 충분하다고 본다. 그러나 조사에서 관리 소홀이 드러나면 예방 가능형이 되고 재건 전략이 필요해진다. 이 전환이 해석의 핵심이다.

## 가설

가설은 수집 전에 고정한다. 결과를 보고 바꾸지 않는다. 사건이 3건이라 인과가 아니라 관련성으로 표현한다.

| 가설 | 내용 | 근거 |
|---|---|---|
| H1 | 재건 전략(사과, 보상)이 중심인 발표 뒤 7일의 부정 비율은 발표 전 7일보다 낮을 것이다 | Coombs 2007, 박정연, 서혜선 2025 |
| H1a, H1b (경쟁) | H1a: 사과만 담은 발표도 부정 비율을 낮출 것이다. H1b: 구체적 조치 없이 사과만 하면 부정 비율이 줄지 않고 사과 진정성을 문제 삼는 글이 늘 것이다 | H1a: Nikkhah & Grover 2022. H1b: Li et al. 2025, Park & Choi 2023 |
| H2 | 사과, 보상, 시정을 함께 담은 발표는 사과만 담은 발표보다 부정 비율 감소 폭이 클 것이다. 보상 발표 뒤에는 보상 쟁점 비율이 오를 것이다 | Coombs 2007, Jechle et al. 2025, Goode et al. 2017 |
| H3 | 부인, 축소, 피해자 강조가 중심인 발표 뒤에는 부정 글 중 분노 비율과 책임 추궁 쟁점 비율이 높아질 것이다 | Coombs 2007, Chatterjee et al. 2019, Kuipers & Schönheit 2022 |
| H4 | 부인, 축소가 중심인 발표 뒤에는 언급량이 다시 늘어날 것이다(재점화) | Kuipers & Schönheit 2022 |
| H5 | 언급량은 빨리 줄지만 부정 비율은 그보다 느리게 줄 것이다(관심 감소와 평가 회복의 분리) | 서승우 외 2024, Sabherwal et al. 2025 |
| 기업 비교 명제 | 대응 일관성이 높은 기업일수록 버즈 지속기간이 짧을 것이다. 기업이 3개라 검정하지 않고 사례 비교로 제시한다 | Kuipers & Schönheit 2022, 김보라 외 2017 |

탐색 질문

| RQ | 내용 |
|---|---|
| RQ1 | 같은 발표에 대해 플랫폼(뉴스 댓글, 블로그, 커뮤니티)마다 여론 변화와 쟁점이 어떻게 다른가 |
| RQ2 | 피해 규모가 큰 사고(쿠팡)일수록 공포 비율이 높은가 (Chatterjee et al. 2019) |
| RQ3 | 후속 사고가 터지면 앞선 기업 언급과 부정 비율이 다시 늘고, 비난 대상이 업계와 정부로 옮겨 가는가 (Kashmiri et al. 2017) |

## 여론 지표

| 지표 | 정의 | 단위 |
|---|---|---|
| 언급량 | 글 수 + 댓글 수 | 일 |
| 부정 비율 | 부정 문서 수 / 전체 문서 수 | 일 (적으면 주), 발표 전후, 기업 전체 |
| 분노, 공포 비율 | 각 감정 문서 수 / 부정 문서 수 | 일, 발표 전후 |
| 쟁점 비율 | 쟁점 해당 문서 수 / 전체 문서 수 (책임 추궁, 보상, 불안과 2차 피해, 이탈, 소송, 사과 평가, 외부 비난) | 일, 발표 전후 |
| 핵심 키워드 순위 | 시기별 문서 빈도 상위 20개 명사 | 대응 발표 사이 구간 |
| 버즈 지속기간 | 정점 뒤 7일 이동평균 언급량이 정점의 10% 아래로 처음 내려간 날 - D0. 20% 기준도 함께 보고 | 기업 |
| 재점화 | 종료일 이후 언급량이 정점의 30% 이상으로 다시 오른 경우 | 기업 |
| 반감기 | 기준선(D-14 ~ D-1) 대비 정점 초과분이 절반으로 줄기까지 걸린 일수. 언급량과 부정 비율 각각 | 기업 |

## 분석 방법

| 분석 | 방법 | 가설 |
|---|---|---|
| 타임라인 | 기업별 일별 언급량과 부정 비율 그래프에 대응 발표와 외부 사건 표시 | 전체 |
| 발표 전후 비교 | 발표 전 7일과 후 7일의 차이(Δ). 카이제곱, 부트스트랩 신뢰구간. 전후 3일과 14일로도 다시 봄 | H1, H3, H4 |
| 단절 시계열(ITS) | 일별 부정 비율 = 추세 + 발표 직후 수준 변화 + 기울기 변화 + 외부 사건 더미 + 요일 | H1, H3 |
| 전략별, 조합별 비교 | 발표들의 Δ를 전략 점수, 발표 지연, 기업 고정효과로 회귀. 발표 수가 적어 탐색적으로 해석 | H1a, H1b, H2, H3 |
| 회복 분석 | 언급량 반감기와 부정 비율 반감기 비교 | H5 |
| 사례 비교 | 기업별 전략 프로필과 여론 결과를 Kuipers & Schönheit(2022) 표 형식으로 비교 | 기업 비교 명제 |
| 플랫폼 비교 | 같은 발표의 플랫폼별 Δ와 쟁점 구성 | RQ1 |

판정 기준: 유의수준 0.05. 다만 p값만으로 채택하지 않고 효과 방향, 크기, 신뢰구간, 표본 수를 함께 본다. 외부 사건이 겹친 발표는 표시하고, 뺀 결과도 함께 보고한다.

## 감성, 감정, 쟁점 분류

- 정답 표본 600건(플랫폼 x 기업 12칸, 칸마다 50건)을 세 사람이 나눠 라벨링한다. 그중 60건은 세 사람 모두 라벨링해 Krippendorff α를 보고한다. 시간 제약으로 세 몫 모두 AI(Claude 2몫, 가은이 쓰는 AI 1몫)가 같은 규칙으로 라벨링했고, α는 두 AI 시스템 사이 값이다. 사람 정답이 없다는 점은 연구 한계로 보고한다. 396건은 분류기 선택용, 204건은 최종 평가용. 규칙은 [11_labeling_guide.md](11_labeling_guide.md).
- 분류기 후보: KNU 사전과 도메인 사전, KcELECTRA 미세조정, LLM 제로샷. 평가용 200건의 macro-F1이 가장 높은 것을 쓰고 정확도를 보고한다.
- 쟁점은 사전(키워드 목록)으로 표시하고 쟁점별 30건을 직접 읽어 확인한다. LDA는 탐색용으로만 쓴다.

## 참고문헌

- Coombs, W. T. (2007). Protecting organization reputations during a crisis. Corporate Reputation Review, 10(3), 163-176.
- Kuipers, S., & Schönheit, M. (2022). Data breaches and effective crisis communication. Corporate Reputation Review, 25, 176-197.
- Nikkhah, H. R., & Grover, V. (2022). An empirical investigation of company response to data breaches. MIS Quarterly, 46(4), 2163-2196.
- Jechle, Schuetz, & Gewald (2025). Decoding data breach response strategies: Insights from SCCT using topic modeling. ECIS 2025.
- Li et al. (2025). Understanding effective data breach response strategies through the lens of SCCT. ICIS 2025.
- Goode, S., Hoehle, H., Venkatesh, V., & Brown, S. A. (2017). User compensation as a data breach recovery action. MIS Quarterly, 41(3), 703-727.
- Chatterjee, S., Gao, X., Sarkar, S., & Uzmanoglu, C. (2019). Reacting to the scope of a data breach. Journal of Business Research, 101, 183-193.
- Park & Choi (2023). Comparing public responses to apologies. Quality & Quantity, 57(4), 3603-3620.
- Hayes, A. F., & Krippendorff, K. (2007). Answering the call for a standard reliability measure for coding data. Communication Methods and Measures, 1(1), 77-89.
- 박정연, 서혜선 (2025). SNS 텍스트 데이터 기반 SKT 해킹 사건 관련 여론 동향 분석. Journal of The Korean Data Analysis Society, 27(5), 1567-1576.
- 한민수, 민진영 (2024). 개인정보 유출 사건에 대한 대중의 반응 연구: 주가와 댓글을 통한 탐색적 분석. 경영정보학연구, 26(3), 241-259. doi:10.14329/isr.2024.26.3.241
- 서승우, 고영준, 이홍주 (2024). 온라인 정보 보호: 소셜 미디어 내 정보 유출 반응 분석. 지식경영연구, 25(1), 1-19. doi:10.15813/kmr.2024.25.1.001
- 김보라, 김우희, 정윤혁 (2017). 기업의 위기대응전략에 대한 소셜 미디어 이용자의 반응 연구. 한국빅데이터학회지, 2(1), 27-39.
- Kim, H., Park, J., Cha, M., & Jeong, J. (2015). The effect of bad news and CEO apology of corporate on user responses in social media. PLoS ONE, 10(5), e0126358.
- Ma, L., & Zhan, M. (2016). Effects of attributed responsibility and response strategies on organizational reputation: A meta-analysis of situational crisis communication theory research. Journal of Public Relations Research, 28(2), 102-119. doi:10.1080/1062726X.2016.1166367
- Sinanaj, G., Muntermann, J., & Cziesla, T. (2015). How data breaches ruin firm reputation on social media! Insights from a sentiment-based event study. Wirtschaftsinformatik 2015, 902-916.
- Kashmiri, S., Nicol, C., & Hsu, L. (2017). Birds of a feather: Intra-industry spillover of the Target customer data breach and the shielding role of IT, marketing, and CSR. Journal of the Academy of Marketing Science, 45(2), 208-228.
- Pfeffer, J., Zorbach, T., & Carley, K. M. (2014). Understanding online firestorms: Negative word-of-mouth dynamics in social media networks. Journal of Marketing Communications, 20(1-2), 117-128.
- Simonsohn, U., Simmons, J. P., & Nelson, L. D. (2020). Specification curve analysis. Nature Human Behaviour, 4(11), 1208-1214. doi:10.1038/s41562-020-0912-z
- Steegen, S., Tuerlinckx, F., Gelman, A., & Vanpaemel, W. (2016). Increasing transparency through a multiverse analysis. Perspectives on Psychological Science, 11(5), 702-712. doi:10.1177/1745691616658637
- Benoit, W. L. (1997). Image repair discourse and crisis communication. Public Relations Review, 23(2), 177-186.
- 민지선, 최성락 (2015). 위기 유형별 위기 대응 커뮤니케이션 전략 실태 연구. 한국콘텐츠학회논문지, 15(12).

확인 필요: Sabherwal et al.(ISR)는 Schlackl, Pethig, Hoehle, Sabherwal(SSRN 5904902)로 보임, 이은곤(2025) 존재 여부. 박정연, 서혜선(2025), 한민수, 민진영(2024), 서승우 외(2024), 김보라 외(2017), Kashmiri 외(2017), Pfeffer 외(2014)는 2026-12-07에 서지를 확인했다. 기여 주장에 쓰는 문헌의 원문 확인은 [16_contribution_evidence.md](16_contribution_evidence.md).

전처리, 라벨링, 집계 기준별 근거 문헌은 [13_criteria_references.md](13_criteria_references.md).
