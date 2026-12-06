"""Kaggle GPU에서 LLM으로 라벨링할 입력 파일을 만든다. 작성자 해시, URL은 넣지 않는다.

- DATA/kaggle/to_label.csv: 분석 대상 행 전부 (relevant=1, 분석 구간 안, 중복 아님)
- DATA/kaggle/gold_items.csv: 정답 600건 (같은 칸 + 정답 라벨, dev/test)

칸: key(company|doc_id), platform, company, doc_type, ctx(기사, 영상, 본글 제목), parent(답글의 상위 댓글), text.
블로그 글은 앞 BLOG_CHARS자, 나머지는 앞 TEXT_CHARS자만 넣는다 (Kaggle 처리 시간을 줄인다).
드라이브 kaggle/에 올리고, Kaggle에는 비공개 Dataset으로 올린다. 깃에는 올리지 않는다.

    python scripts/export_for_kaggle.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402

OUT = DATA / "kaggle"
BLOG_CHARS, TEXT_CHARS, CTX_CHARS, PARENT_CHARS = 500, 400, 100, 150
GOLD_COLS = ["관련", "감성", "감정", "책임 추궁", "보상", "불안과 2차 피해", "이탈", "소송", "사과 평가", "외부 비난"]


def clean(s: pd.Series, n: int) -> pd.Series:
    """줄바꿈과 겹친 공백을 하나로 줄이고 앞 n자만 남긴다."""
    return s.fillna("").str.replace(r"\s+", " ", regex=True).str.strip().str[:n]


def build(docs: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """rows(docs의 일부)에 맥락과 상위 댓글을 붙여 Kaggle 입력 형식으로 만든다."""
    flags = pd.read_csv(DATA / "processed" / "topic_flags.csv", dtype=str, keep_default_na=False,
                        encoding=CONFIG["encoding"]).set_index(["company", "unit_id"])["unit_title"]
    ctx = flags.reindex(pd.MultiIndex.from_frame(rows[["company", "unit_id"]])).fillna("").to_numpy()
    ctx = pd.Series(ctx, index=rows.index).where(rows["doc_type"] != "post", rows["title"])
    text_of = docs.drop_duplicates(["company", "doc_id"]).set_index(["company", "doc_id"])["text"]
    parent = pd.Series("", index=rows.index)
    rep = rows["doc_type"] == "reply"
    parent[rep] = text_of.reindex(pd.MultiIndex.from_frame(rows.loc[rep, ["company", "parent_id"]])).fillna("").to_numpy()
    limit = rows["platform"].map(lambda p: BLOG_CHARS if p == "BLOG" else TEXT_CHARS)
    text = rows["text"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.DataFrame({
        "key": rows["company"] + "|" + rows["doc_id"],
        "platform": rows["platform"], "company": rows["company"], "doc_type": rows["doc_type"],
        "ctx": clean(ctx, CTX_CHARS), "parent": clean(parent, PARENT_CHARS),
        "text": [t[:n] for t, n in zip(text, limit)],
    })


def main() -> None:
    """to_label.csv와 gold_items.csv를 만든다."""
    docs = pd.read_csv(DATA / "processed" / "docs.csv", dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    ana = docs[(docs["relevant"] == "1") & (docs["in_window"] == "1") & (docs["dup_of"] == "")]
    OUT.mkdir(parents=True, exist_ok=True)
    to_label = build(docs, ana)
    to_label.to_csv(OUT / "to_label.csv", index=False, encoding="utf-8")

    gold = pd.read_csv(DATA / "labels" / "gold.csv", dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    rows = docs.drop_duplicates(["company", "doc_id"]).merge(gold[["company", "doc_id"]], on=["company", "doc_id"])
    items = build(docs, rows)
    gold["key"] = gold["company"] + "|" + gold["doc_id"]
    items = items.merge(gold[["key", "item_id", "split", *GOLD_COLS]], on="key")
    items.to_csv(OUT / "gold_items.csv", index=False, encoding="utf-8")
    size = (OUT / "to_label.csv").stat().st_size / 1e6
    print(f"to_label.csv {len(to_label):,}행 ({size:.0f}MB), 글자 수 합 {to_label['text'].str.len().sum():,}")
    print(f"gold_items.csv {len(items)}행")


if __name__ == "__main__":
    main()
