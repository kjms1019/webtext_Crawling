"""Kaggle 결과(bert_out.zip)를 Qwen 라벨과 비교하고, 같은 비율 검정을 BERT 라벨로 다시 돌린다.

    python research/junmo/score_bert.py ~/Downloads/bert_out.zip
출력: data/analysis/junmo/method_compare.csv, labels_{bert,kote}.csv, full_agreement.csv, 그리고 ratio_tests.py의 *_bert, *_kote 표.
labels_{bert,kote}.csv는 상운 stat_tests.py --labels에 그대로 넣을 수 있다 (sentiment, emotion 칸).
BERT는 부정 여부만 예측하므로 BERT 라벨의 감정(분노 등) 결과는 해석하지 않는다. 감정은 KOTE 라벨로 본다.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score

import ratio_tests
from ratio_tests import DATA, OUT

ANGER = ["화남/분노", "증오/혐오", "짜증", "역겨움/징그러움"]
FEAR, CYNIC = ["불안/걱정", "공포/무서움"], ["의심/불신", "어이없음", "한심함", "지긋지긋"]
KOTE_NEG = ANGER + FEAR + CYNIC + ["불평/불만", "안타까움/실망", "경악", "절망", "패배/자기혐오", "슬픔", "힘듦/지침", "서러움"]
NAMES = {"pred_lexicon": "감성사전 (KNU)", "pred_tfidf": "TF-IDF + 로지스틱", "pred_klue_bert": "KLUE-BERT 미세조정",
         "pred_kcelectra": "KcELECTRA 미세조정", "pred_kote05": "KOTE (기준 0.5)", "pred_kote": "KOTE (dev 기준값)",
         "pred_qwen": "Qwen2.5-14B (본 연구)"}


def main(path: str) -> None:
    z = zipfile.ZipFile(path)
    rd = lambda n: pd.read_csv(io.BytesIO(z.read(next(x for x in z.namelist() if x.endswith("/" + n)))),  # noqa: E731
                               encoding="utf-8-sig", keep_default_na=False)
    g, gk, fb, fk = rd("gold_predictions.csv"), rd("gold_kote.csv"), rd("full_bert.csv"), rd("full_kote.csv")
    d = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig",
                    usecols=["company", "doc_id", "platform", "label_ok", "sentiment", "emotion"])
    d["key"] = d["company"] + "|" + d["doc_id"]
    d = d.drop_duplicates("key")
    g = g.merge(d[["key", "label_ok", "sentiment"]], on="key", how="left", validate="1:1")
    y, dev, te = (g["감성"] == "부정").astype(int), g["split"] == "dev", g["split"] == "test"
    g["pred_qwen"] = (g["sentiment"] == "부정").astype(int)
    ks = gk.set_index("key").loc[g["key"], KOTE_NEG].max(axis=1).to_numpy()
    cut = max(np.arange(0.3, 0.99, 0.02), key=lambda t: f1_score(y[dev], ks[dev] >= t, average="macro"))
    g["pred_kote05"], g["pred_kote"] = (ks >= 0.5).astype(int), (ks >= cut).astype(int)

    rng, rows = np.random.default_rng(20261216), []
    yt, q = y[te].to_numpy(), g.loc[te, "pred_qwen"].to_numpy()
    idx = rng.integers(0, len(yt), (2000, len(yt)))
    for c, nm in NAMES.items():
        p = g.loc[te, c].to_numpy()
        f = [f1_score(yt[i], p[i], average="macro") for i in idx]
        n10, n01 = int(((q == yt) & (p != yt)).sum()), int(((q != yt) & (p == yt)).sum())
        rows.append({"method": nm, "n_test": len(yt), "accuracy": accuracy_score(yt, p), "macro_f1": f1_score(yt, p, average="macro"),
                     "lo": np.percentile(f, 2.5), "hi": np.percentile(f, 97.5), "neg_precision": precision_score(yt, p, zero_division=0),
                     "neg_recall": recall_score(yt, p), "neg_f1": f1_score(yt, p), "gold_neg_rate": yt.mean(),
                     "pred_neg_rate": p.mean(), "agree_qwen": (p == q).mean(),
                     "mcnemar_p_vs_qwen": binomtest(n10, n10 + n01).pvalue if n10 + n01 else np.nan})
    r = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    r.to_csv(OUT / "method_compare.csv", index=False, encoding="utf-8-sig")
    print(r.round(3).to_string())
    print(json.loads(z.read(next(x for x in z.namelist() if x.endswith("/cv.json")))), "KOTE 기준값", round(float(cut), 2))

    ok = d[d["label_ok"] == "1"].set_index("key")
    S = fk.set_index("key").loc[ok.index]
    grp = np.column_stack([S[c].max(axis=1) for c in (ANGER, FEAR, CYNIC)])
    ok["bert"] = fb.set_index("key").loc[ok.index, "neg"].astype(int)
    ok["kote"] = (S[KOTE_NEG].max(axis=1) >= cut).astype(int)
    ok["anger_kote"] = ((grp.argmax(1) == 0) & (grp.max(1) >= 0.5)).astype(int)  # 상운 c_emotion.py의 규칙 0
    ok["qwen"] = (ok["sentiment"] == "부정").astype(int)
    # sentiment, emotion 칸은 상운 stat_tests.py --labels 형식. 부정이 아니게 된 글은 중립, 관련 여부는 Qwen 그대로
    sent = lambda m: np.where(ok[m] == 1, "부정", np.where(ok["sentiment"] == "부정", "중립", ok["sentiment"]))  # noqa: E731
    emo_k = np.where(grp.max(1) >= 0.5, np.array(["분노", "불안과 공포", "불신과 냉소"])[grp.argmax(1)], "기타")
    ok[["company", "doc_id"]].assign(neg=ok["bert"], sentiment=sent("bert"),
                                     emotion=np.where((ok["bert"] == 1) & (ok["qwen"] == 1), ok["emotion"], "")
                                     ).to_csv(OUT / "labels_bert.csv", index=False, encoding="utf-8-sig")
    ok[["company", "doc_id"]].assign(neg=ok["kote"], anger=ok["anger_kote"], sentiment=sent("kote"),
                                     emotion=np.where(ok["kote"] == 1, emo_k, "")
                                     ).to_csv(OUT / "labels_kote.csv", index=False, encoding="utf-8-sig")
    a = pd.DataFrame([{"model": m, "scope": k, "n": len(t), "neg_rate_qwen": t["qwen"].mean(), "neg_rate_model": t[m].mean(),
                       "agree": (t["qwen"] == t[m]).mean(), "kappa": cohen_kappa_score(t["qwen"], t[m])}
                      for m in ("bert", "kote") for k, t in [("전체", ok), *ok.groupby("platform"), *ok.groupby("company")]])
    a.to_csv(OUT / "full_agreement.csv", index=False, encoding="utf-8-sig")
    print(a.round(3).to_string())
    for m in ("bert", "kote"):
        print(f"\n##### 비율 검정: {m} 라벨")
        ratio_tests.main(m)


if __name__ == "__main__":
    main(sys.argv[1])
