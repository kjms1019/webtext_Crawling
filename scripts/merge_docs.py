"""네 플랫폼 원자료를 processed/docs.csv 하나로 합친다. 원자료는 바꾸지 않는다.

먼저 scripts/flag_topic.py를 돌려 processed/topic_flags.csv를 만들어 둔다.
원자료 칼럼에 다음을 더한다 (docs/03_datasets.md의 docs.csv 절).
- unit_id: 판정 단위 글 ID (뉴스는 기사, 블로그와 보배드림은 본글, 유튜브는 영상)
- d_n: 그 기업 D0로부터 며칠째 (작성일 기준)
- in_window: 분석 구간(D-14 ~ D+180) 안이면 1
- topic_flag, relevant: topic_flags.csv의 표시와 manual_keep을 반영한 값
- is_ad: topic_flag가 광고 또는 보상후기면 1
- co_mention: 제목과 본문에 다른 대상 기업이 나오면 그 기업 코드 (여럿이면 ;로 잇는다)
- mentions_skt: SKT를 함께 언급하면 1
- dup_of: 같은 플랫폼, 기업 안에서 제목과 50자 이상 본문이 똑같은 앞 글이 있으면 그 doc_id (복사해 붙인 댓글 등)

같은 기사가 여러 기업 파일에 들어간 경우가 있어 키는 (company, doc_id)다.

    python scripts/merge_docs.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, d0  # noqa: E402
from scripts.flag_topic import has_name, root_ids  # noqa: E402

OUT = DATA / "processed" / "docs.csv"
FLAGS = DATA / "processed" / "topic_flags.csv"
SKT = re.compile(r"(?<![A-Za-z])SKT(?![A-Za-z])|SK\s*텔레콤|에스케이텔레콤", re.IGNORECASE)
DUP_MIN_LEN = 50


def load_raw() -> pd.DataFrame:
    """raw/ 아래 모든 원자료 CSV를 읽어 하나로 붙인다."""
    files = [f for f in sorted((DATA / "raw").glob("*/*.csv")) if not f.name.startswith("EXAMPLE")]
    return pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"]) for f in files],
                     ignore_index=True)


def add_unit_id(df: pd.DataFrame) -> pd.Series:
    """기업 파일마다 각 행이 속한 글 ID를 구한다."""
    return pd.concat([root_ids(g) for _, g in df.groupby(["platform", "company"])]).reindex(df.index)


def co_mentions(text: str, company: str) -> str:
    """글에 나오는 다른 대상 기업 코드를 ;로 이어 돌려준다."""
    return ";".join(c for c in CONFIG["companies"] if c != company and has_name(text, c))


def main() -> None:
    """docs.csv를 만들고 행 수를 출력한다."""
    df = load_raw()
    df["unit_id"] = add_unit_id(df)
    day = pd.to_datetime(df["created_at"].str[:10], errors="coerce")
    base = pd.to_datetime(df["company"].map(lambda c: d0(c).isoformat()))
    df["d_n"] = (day - base).dt.days.astype("Int64")
    w = CONFIG["window"]
    df["in_window"] = df["d_n"].between(w["analyze_from_day"], w["analyze_to_day"]).fillna(False).astype(int)

    flags = pd.read_csv(FLAGS, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    flags = flags.set_index(["company", "unit_id"])
    key = pd.MultiIndex.from_frame(df[["company", "unit_id"]])
    df["topic_flag"] = flags["flag"].reindex(key).fillna("").to_numpy()
    df["relevant"] = flags["relevant"].reindex(key).fillna("0").astype(int).to_numpy()
    df["is_ad"] = df["topic_flag"].isin(["광고", "보상후기"]).astype(int)

    text = df["title"] + " " + df["text"]
    df["co_mention"] = [co_mentions(t, c) for t, c in zip(text, df["company"])]
    df["mentions_skt"] = text.str.contains(SKT).astype(int)

    df["dup_of"] = ""
    long = df["text"].str.len() >= DUP_MIN_LEN
    # 유튜브 영상 설명처럼 채널 공통 문구가 반복되는 글은 제목이 달라 중복이 아니다
    first = df[long].groupby(["platform", "company", "title", "text"])["doc_id"].transform("first").reindex(df.index)
    dup = long & first.notna() & (first != df["doc_id"])
    df.loc[dup, "dup_of"] = first[dup]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding=CONFIG["encoding"])
    print(f"{len(df):,}행 저장: {OUT}")
    print(f"relevant {df['relevant'].sum():,}행, 분석 구간 안 relevant {(df['relevant'] & df['in_window']).sum():,}행, "
          f"중복 {(df['dup_of'] != '').sum():,}행")


if __name__ == "__main__":
    main()
