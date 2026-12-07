"""계보 C 1단계: 부정 글과 정답 표본에 KOTE 감정 점수(44개, 시그모이드)를 붙인다.

모델: searle-j/kote_for_easygoing_people (KcELECTRA를 KOTE(Jeon et al. 2022) 한국어 온라인 댓글 감정 데이터로
학습한 공개 모델, 44개 감정 다중 라벨). 대상은 공통 분석 대상 중 LLM이 부정으로 본 글(in_analysis=1, 감성 부정)과
정답 표본 600건 전부다. 입력은 원문 앞 128토큰 (블로그는 제목 + 본문 앞부분).

결과는 묶음마다 research/sangun/.cache/kote/에 저장하므로 끊겨도 이어서 돈다. 모두 끝나면
DATA/analysis/sangun/c_kote_scores.csv(company, doc_id, 44개 점수)를 만든다. CPU에서 약 1시간.

    python research/sangun/c_kote.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common_sangun import DATA, ENC, OUT

MODEL = "searle-j/kote_for_easygoing_people"
CHUNK = 2000
BATCH = 64
MAX_LEN = 128


def targets() -> pd.DataFrame:
    """KOTE를 붙일 글: 분석 대상의 부정 글 + 정답 표본. (company, doc_id)로 한 번만."""
    d = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False, encoding=ENC,
                    usecols=["company", "doc_id", "platform", "doc_type", "title", "text", "in_analysis", "sentiment"])
    g = pd.read_csv(DATA / "labels" / "gold.csv", dtype=str, keep_default_na=False, encoding=ENC,
                    usecols=["company", "doc_id"])
    key = set(zip(g["company"], g["doc_id"]))
    neg = (d["in_analysis"] == "1") & (d["sentiment"] == "부정")
    gold = pd.Series([k in key for k in zip(d["company"], d["doc_id"])], index=d.index)
    t = d[neg | gold].drop_duplicates(["company", "doc_id"]).copy()
    post = (t["platform"] == "BLOG") | (t["doc_type"] == "post")
    t["input"] = np.where(post, t["title"] + " " + t["text"], t["text"])
    t["input"] = t["input"].str.replace(r"\s+", " ", regex=True).str.slice(0, 400)
    t["len"] = t["input"].str.len()
    return t.sort_values("len").reset_index(drop=True)[["company", "doc_id", "input"]]


def main() -> None:
    from pathlib import Path
    cache = Path(__file__).resolve().parent / ".cache" / "kote"
    cache.mkdir(parents=True, exist_ok=True)
    t = targets()
    print(f"대상 {len(t):,}건, 묶음 {int(np.ceil(len(t) / CHUNK))}개")
    tok = AutoTokenizer.from_pretrained(MODEL)
    mod = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    labels = [mod.config.id2label[i] for i in range(mod.config.num_labels)]
    t0 = time.time()
    for ci, s in enumerate(range(0, len(t), CHUNK)):
        f = cache / f"part_{ci:04d}.pkl"
        if f.exists():
            continue
        part = t.iloc[s:s + CHUNK]
        probs = []
        with torch.inference_mode():
            for b in range(0, len(part), BATCH):
                x = tok(part["input"].iloc[b:b + BATCH].tolist(), padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt")
                probs.append(torch.sigmoid(mod(**x).logits).numpy())
        out = pd.concat([part[["company", "doc_id"]].reset_index(drop=True),
                         pd.DataFrame(np.vstack(probs).round(4), columns=labels)], axis=1)
        out.to_pickle(f)
        print(f"묶음 {ci} 완료 ({s + len(part):,}/{len(t):,}, {time.time() - t0:.0f}초)", flush=True)
    allp = pd.concat([pd.read_pickle(p) for p in sorted(cache.glob("part_*.pkl"))], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    allp.to_csv(OUT / "c_kote_scores.csv", index=False, encoding=ENC)
    print(f"저장: analysis/sangun/c_kote_scores.csv ({len(allp):,}행)")


if __name__ == "__main__":
    main()
