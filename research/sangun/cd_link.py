"""계보 C와 D 잇기: 토픽마다 그 토픽이 중심인 문서(기사, 영상, 본글)의 부정 글 감정 구성.

d_topics.py와 같은 데이터, 같은 시드로 K = 15 LDA를 다시 맞춘다(배치 학습이라 결과가 같다). 문서마다 가장 비중이 큰
토픽(주 토픽)을 정하고, 그 문서에 속한 부정 글의 KOTE 감정(c_emotion.py의 emotion_C) 비율을 센다.
문서-토픽 비율도 저장해 팀원이 다시 쓸 수 있게 한다.

입력: DATA/processed/docs_labeled.csv, DATA/analysis/sangun/c_emotion_labels.csv, research/sangun/.cache/d_tokens.pkl
출력: DATA/analysis/sangun/cd_topic_emotion.csv, cd_unit_topics.csv

    python research/sangun/cd_link.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from common_sangun import ENC, OUT, md, save
from d_topics import fit_lda, load_texts, make_units, sample_train, tokenize

K = 15
EMO = ["분노", "불안과 공포", "불신과 냉소", "기타"]


def main() -> None:
    d = load_texts()
    d["tokens"] = tokenize(d)
    u = make_units(d)
    cv = CountVectorizer(analyzer=str.split, binary=True, min_df=10, max_df=0.4)
    X = cv.fit_transform(u["tokens"])
    m = fit_lda(X[sample_train(u)], K)
    theta = m.transform(X)
    tcols = [f"T{i + 1:02d}" for i in range(K)]
    u = pd.concat([u.drop(columns=["tokens"]), pd.DataFrame(theta.round(4), columns=tcols)], axis=1)
    u["main_topic"] = np.array(tcols)[theta.argmax(axis=1)]
    u["main_share"] = theta.max(axis=1).round(3)

    e = pd.read_csv(OUT / "c_emotion_labels.csv", encoding=ENC, dtype={"doc_id": str})
    d = d[~d["near_dup"]].assign(unit=lambda x: np.where(x["platform"] == "BLOG", x["doc_id"], x["unit_id"]))
    neg = d.merge(e[["company", "doc_id", "emotion_C"]], on=["company", "doc_id"])
    neg = neg.merge(u[["company", "platform", "unit", "main_topic", "main_share"]],
                    on=["company", "platform", "unit"])
    neg = neg[neg["main_share"] >= 0.3]  # 주 토픽이 뚜렷한 문서만

    def tab(x: pd.DataFrame) -> pd.DataFrame:
        t = pd.crosstab(x["main_topic"], x["emotion_C"], normalize="index").reindex(columns=EMO, fill_value=0)
        t["n_neg"] = x.groupby("main_topic").size()
        return t
    all_ = tab(neg).assign(scope="전체").reset_index()
    nob = tab(neg[neg["platform"] != "BLOG"]).assign(scope="블로그 제외").reset_index()
    out = pd.concat([all_, nob])
    save(out, "cd_topic_emotion")
    save(u, "cd_unit_topics")
    print(md(out))


if __name__ == "__main__":
    main()
