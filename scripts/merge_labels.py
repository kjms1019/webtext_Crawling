"""Kaggle LLM 라벨(jsonl)을 docs.csv에 붙여 processed/docs_labeled.csv를 만든다.

입력: DATA/kaggle/full_out/out/full_qwen14_*.jsonl (Kaggle 노트북 Output의 out 폴더를 그대로 푼 것)
출력: DATA/processed/docs_labeled.csv. docs.csv의 모든 행을 그대로 두고 아래 칼럼을 더한다.

| 칼럼 | 값 |
|---|---|
| label_ok | LLM이 라벨링해 해석까지 됐으면 1, 해석 실패 0, 라벨링 대상이 아니면 빈칸 |
| llm_relevant | LLM 판단 관련 1, 관련 없음 0 |
| sentiment, sent_score | 부정 / 중립 / 긍정, -1 / 0 / 1 |
| emotion | 분노 / 불안과 공포 / 불신과 냉소 / 기타 (부정 문서만) |
| issue_* | 쟁점 7개 0/1 (관련 문서만) |
| in_analysis | 분석 대상 1: relevant=1, 분석 구간 안, 중복 아님, label_ok=1, llm_relevant=1 |

    python scripts/merge_labels.py [jsonl 폴더]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402

SRC = DATA / "kaggle" / "full_out" / "out"
OUT = DATA / "processed" / "docs_labeled.csv"
TAG = "full_qwen14"
ISSUE_COLS = {"책임 추궁": "issue_blame", "보상": "issue_comp", "불안과 2차 피해": "issue_fear", "이탈": "issue_churn",
              "소송": "issue_lawsuit", "사과 평가": "issue_apology", "외부 비난": "issue_external"}
SCORE = {"부정": "-1", "중립": "0", "긍정": "1"}


def load_labels(src: Path) -> pd.DataFrame:
    """jsonl을 모두 읽어 key마다 한 행으로 만든다. 같은 key가 여러 번이면 해석 성공한 마지막 값을 쓴다."""
    files = sorted(glob.glob(str(src / f"{TAG}_*.jsonl")))
    if not files:
        raise SystemExit(f"{src}에 {TAG}_*.jsonl이 없습니다.")
    recs = [json.loads(line) for f in files for line in open(f, encoding="utf-8") if line.strip()]
    lab = pd.DataFrame(recs).sort_values("ok", kind="stable").drop_duplicates("key", keep="last")
    print(f"jsonl {len(files)}개, {len(recs):,}행, key {len(lab):,}개, 해석 실패 {(lab['ok'] == 0).sum():,}")
    return lab


def to_columns(lab: pd.DataFrame) -> pd.DataFrame:
    """LLM 출력(한국어 칸)을 docs_labeled 칼럼으로 바꾼다. 규칙: 관련 없음이면 나머지 비움, 부정이 아니면 감정 비움."""
    ok = lab["ok"].astype(int) == 1
    rel = ok & (lab["관련"] == "관련")
    out = pd.DataFrame({"key": lab["key"], "label_ok": ok.astype(int).astype(str)})
    out["llm_relevant"] = rel.astype(int).astype(str).where(ok, "")
    out["sentiment"] = lab["감성"].fillna("").where(rel, "")
    out["sent_score"] = out["sentiment"].map(SCORE).fillna("")
    out["emotion"] = lab["감정"].fillna("").where(rel & (out["sentiment"] == "부정"), "")
    for ko, col in ISSUE_COLS.items():
        v = lab[ko].fillna("").astype(str).replace({"1.0": "1", "0.0": "0"}) if ko in lab else pd.Series("", index=lab.index)
        out[col] = v.where(v == "1", "0").where(rel, "")
    return out


def main() -> None:
    """docs.csv에 라벨을 붙여 docs_labeled.csv로 저장하고 요약을 출력한다."""
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    lab = to_columns(load_labels(src))
    docs = pd.read_csv(DATA / "processed" / "docs.csv", dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    target = (docs["relevant"] == "1") & (docs["in_window"] == "1") & (docs["dup_of"] == "")
    key = docs["company"] + "|" + docs["doc_id"]
    missing = set(key[target]) - set(lab["key"])
    if missing:
        print(f"주의: 라벨링 대상 중 라벨 없는 행 {len(missing):,}건 (예: {sorted(missing)[:3]})")
    lab = lab.set_index("key")
    cols = [c for c in lab.columns]
    merged = lab.reindex(key.where(target, "")).fillna("")
    for c in cols:
        docs[c] = merged[c].to_numpy()
    docs["in_analysis"] = (target & (docs["label_ok"] == "1") & (docs["llm_relevant"] == "1")).astype(int).astype(str)
    docs.to_csv(OUT, index=False, encoding=CONFIG["encoding"])

    a = docs[docs["in_analysis"] == "1"]
    print(f"저장: {OUT} ({len(docs):,}행, 라벨링 대상 {target.sum():,}, 분석 대상 {len(a):,})")
    print(pd.crosstab(a["platform"], a["sentiment"], normalize="index").round(3))


if __name__ == "__main__":
    main()
