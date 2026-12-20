"""Kaggle GPU에서 감성 분류를 다른 방법(사전, TF-IDF, BERT 계열)으로 다시 해서 Qwen 라벨을 검증한다 (교수님 피드백).

목표 변수는 본 연구 주 지표(neg_share)와 같은 "부정 여부"다: 감성 부정 = 1, 중립, 긍정, 관련 없음 = 0.
학습과 설정 고르기는 정답 dev 396건에서만 하고, test 204건은 마지막 평가에만 쓴다. 입력은 Qwen에 준 것과 같다.

- 사전: KNU 한국어 감성사전 극성 합 < 기준값 (dev에서 고름)
- TF-IDF: 글자 2~5-gram + 로지스틱 회귀 (C는 dev 5겹 교차검증)
- KLUE-BERT, KcELECTRA: dev 396건 미세조정 (에폭은 dev 5겹 교차검증, 시드 5개 평균)
- KOTE: 사람이 라벨링한 한국어 댓글 감정 데이터로 학습한 공개 모델. 우리 정답으로 학습하지 않으므로
  정답 표본(AI 라벨)과 독립된 검증이 된다. 부정 감정 점수 최댓값 >= 0.5(고정) 또는 dev에서 고른 기준값
전체 16.7만 건은 dev 교차검증 점수가 높은 미세조정 모델과 KOTE로 다시 라벨링한다.

입력: webtext-label 데이터셋의 gold_items.csv, to_label.csv (Qwen 때 올린 것 그대로)
출력(OUT_DIR): gold_predictions.csv, cv.json, seeds.csv, full_bert.csv, full_kote.csv
내려받은 뒤: python research/junmo/score_bert.py
    python bert_compare.py            # 전체
    python bert_compare.py --smoke    # 흐름 점검 (몇십 건)
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

SMOKE = "--smoke" in sys.argv
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working/bert_out"))
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
SEEDS, EPOCHS, MAX_LEN, BS, LR = [0, 1, 2, 3, 4], [3, 5, 8], 160, 16, 3e-5
BERTS = {"klue_bert": "klue/bert-base", "kcelectra": "beomi/KcELECTRA-base-v2022"}
KOTE = "searle-j/kote_for_easygoing_people"
KNU = "https://raw.githubusercontent.com/park1200656/KnuSentiLex/master/data/SentiWord_info.json"
if SMOKE:
    SEEDS, EPOCHS, DEV = [0], [1], "cpu"
T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def find(name: str) -> str:
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(f"{os.environ.get('DATA_DIR', '.')}/{name}")
    if not hits:
        sys.exit(f"{name}을 못 찾음: 노트북 Input에 webtext-label 데이터셋을 붙인다")
    return hits[0]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(find(name), dtype=str, keep_default_na=False, encoding="utf-8-sig")


def pair(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(맥락 + 상위 댓글, 본문) 두 문장 입력."""
    f = lambda s, n: s.str.replace(r"\s+", " ", regex=True).str.strip().str.slice(0, n).to_numpy(dtype=object)  # noqa: E731
    return f(d["ctx"] + " " + d["parent"], 120), f(d["text"], 500)


def forward(mod, tok, b, a=None, bs: int = 128, every: int = 0) -> np.ndarray:
    """로짓. 길이순으로 묶어 빠르게 돌리고 원래 순서로 돌려준다. a가 있으면 두 문장 입력."""
    mod.eval()
    n = np.array([len(x) for x in b]) + (0 if a is None else np.array([len(x) for x in a]))
    order, out = np.argsort(-n), None
    with torch.inference_mode(), torch.autocast("cuda", enabled=DEV == "cuda"):
        for k, s in enumerate(range(0, len(order), bs)):
            i = order[s:s + bs]
            x = (tok(list(b[i]), truncation=True, max_length=128, padding=True, return_tensors="pt") if a is None else
                 tok(list(a[i]), list(b[i]), truncation="longest_first", max_length=MAX_LEN, padding=True, return_tensors="pt"))
            z = mod(**x.to(DEV)).logits.float().cpu().numpy()
            if out is None:
                out = np.zeros((len(b), z.shape[1]), np.float32)
            out[i] = z
            if every and k % every == 0:
                log(f"  {s + len(i):,}/{len(b):,}")
    return out


def p_neg(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(z[:, 0] - z[:, 1]))


def train(path: str, a, b, y, epochs: int, seed: int):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(path)
    mod = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2).to(DEV)
    opt = torch.optim.AdamW(mod.parameters(), lr=LR, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(y) / BS))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    yt = torch.tensor(y)
    for _ in range(epochs):
        mod.train()
        p = rng.permutation(len(y))
        for s in range(0, len(p), BS):
            i = p[s:s + BS]
            x = tok(list(a[i]), list(b[i]), truncation="longest_first", max_length=MAX_LEN, padding=True, return_tensors="pt")
            loss = torch.nn.functional.cross_entropy(mod(**x.to(DEV)).logits, yt[i].to(DEV))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
    return mod, tok


def mf1(y, p) -> float:
    return float(f1_score(y, p, average="macro"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log("장치", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
    g, full = read("gold_items.csv"), read("to_label.csv")
    if SMOKE:
        g = g.groupby("split").head(40).reset_index(drop=True)
        full = full.groupby("platform").head(50).reset_index(drop=True)
    y = (g["감성"] == "부정").astype(int).to_numpy()
    dev, te = np.flatnonzero(g["split"] == "dev"), np.flatnonzero(g["split"] == "test")
    (a, b), (fa, fb) = pair(g), pair(full)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(dev, y[dev]))
    log(f"정답 dev {len(dev)}, test {len(te)}, 전체 {len(full):,}")
    res, cv = {}, {}

    js = json.loads(urllib.request.urlopen(KNU, timeout=60).read())
    lex = [(w["word"], int(w["polarity"])) for w in js if len(w["word"]) >= 2 and int(w["polarity"])]
    s = np.array([sum(v * t.count(w) for w, v in lex if w in t) for t in b])
    c = max(range(-6, 4), key=lambda c: mf1(y[dev], s[dev] < c))
    res["lexicon"], cv["lexicon"] = (s < c).astype(int), {"cut": c}

    txt = np.array([p + " " + q for p, q in zip(a, b)], dtype=object)
    mk = lambda c: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),  # noqa: E731
                                 LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))
    sc = {}
    for c in [0.3, 1, 3, 10]:
        q = np.zeros(len(dev), int)
        for tr, va in folds:
            q[va] = mk(c).fit(txt[dev[tr]], y[dev[tr]]).predict(txt[dev[va]])
        sc[c] = mf1(y[dev], q)
    c = max(sc, key=sc.get)
    res["tfidf"], cv["tfidf"] = mk(c).fit(txt[dev], y[dev]).predict(txt), {"C": c, "cv_macro_f1": sc[c]}
    log("사전, TF-IDF 끝", cv)

    tok = AutoTokenizer.from_pretrained(KOTE)
    mod = AutoModelForSequenceClassification.from_pretrained(KOTE).to(DEV)
    names = [mod.config.id2label[i] for i in range(mod.config.num_labels)]
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    kg = pd.DataFrame(sig(forward(mod, tok, b)), columns=names)
    kg.insert(0, "key", g["key"])
    kg.round(4).to_csv(OUT / "gold_kote.csv", index=False, encoding="utf-8-sig")
    log("KOTE 전체")
    kf = pd.DataFrame(sig(forward(mod, tok, fb, every=200)), columns=names)
    kf.insert(0, "key", full["key"])
    kf.round(4).to_csv(OUT / "full_kote.csv", index=False, encoding="utf-8-sig")
    del mod, kf

    seeds, full_p = [], {}
    for nm, path in BERTS.items():
        sc = {}
        for ep in EPOCHS:
            q = np.zeros(len(dev), int)
            for k, (tr, va) in enumerate(folds[:2] if SMOKE else folds):
                m, t = train(path, a[dev[tr]], b[dev[tr]], y[dev[tr]], ep, k)
                q[va] = p_neg(forward(m, t, b[dev[va]], a[dev[va]])) >= .5
                del m
                torch.cuda.empty_cache()
            sc[ep] = mf1(y[dev], q)
            log(nm, "에폭", ep, "dev 교차검증 macro-F1", round(sc[ep], 3))
        ep = max(sc, key=sc.get)
        cv[nm] = {"epochs": ep, "cv_macro_f1": sc[ep], "cv_all": sc}
        pg, pf = [], []
        for sd in SEEDS:
            m, t = train(path, a[dev], b[dev], y[dev], ep, sd)
            pg.append(p_neg(forward(m, t, b, a)))
            pf.append((m.cpu(), t))
            seeds.append({"model": nm, "seed": sd, "epochs": ep, "test_accuracy": accuracy_score(y[te], pg[-1][te] >= .5),
                          "test_macro_f1": mf1(y[te], pg[-1][te] >= .5)})
            log(seeds[-1])
        g[f"prob_{nm}"] = np.mean(pg, 0)
        res[nm] = (np.mean(pg, 0) >= .5).astype(int)
        full_p[nm] = pf
    best = max(BERTS, key=lambda n: cv[n]["cv_macro_f1"])  # test가 아니라 dev 교차검증으로 고른다
    cv["full_model"] = best
    log("전체 라벨링 모델:", best)
    p = np.mean([p_neg(forward(m.to(DEV), t, fb, fa, every=200)) for m, t in full_p[best]], axis=0)
    pd.DataFrame({"key": full["key"], "prob": p.round(4), "neg": (p >= .5).astype(int)}).to_csv(
        OUT / "full_bert.csv", index=False, encoding="utf-8-sig")

    for k, v in res.items():
        g[f"pred_{k}"] = np.asarray(v).astype(int)
    g.drop(columns=["ctx", "parent", "text"]).to_csv(OUT / "gold_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(seeds).to_csv(OUT / "seeds.csv", index=False, encoding="utf-8-sig")
    json.dump(cv, open(OUT / "cv.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(pd.DataFrame([{"method": k, "test_accuracy": accuracy_score(y[te], g.loc[te, f"pred_{k}"]),
                         "test_macro_f1": mf1(y[te], g.loc[te, f"pred_{k}"])} for k in res]).round(3).to_string())
    log("끝")


if __name__ == "__main__":
    main()
