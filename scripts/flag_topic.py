"""원자료의 글(뉴스는 기사) 단위로 주제 표시를 붙인다. 원자료는 바꾸지 않는다.

표시 기준 (config/study.json의 topic_filter):
- 사고전_무관: 기준일(D0) 전에 나온 글인데 제목에 사고 핵심어가 없다 (예: 쿠팡 노조 탈퇴, 새벽배송).
- 다른기업: 제목에 이 기업 이름이 없고 다른 기업 이름이 있다 (예: 롯데카드 파일에 걸린 쿠팡 사과 기사).
- 확인필요: 제목에 핵심어도 없고 "이 기업 이름 + 사과, 보상, 탈퇴 등 대응어"도 없다.
- 빈칸: 주제에 맞는 글.

결과는 DATA/processed/topic_flags.csv에 쓴다. 사람이 고칠 칸 manual_keep(1 또는 0)을 비워 두고,
값을 적으면 다음 실행 때도 그 값을 유지한다.

    python scripts/flag_topic.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, d0  # noqa: E402

TF = CONFIG["topic_filter"]
CORE = re.compile(TF["core_regex"])
RESP = re.compile(TF["response_regex"])
OUT = DATA / "processed" / "topic_flags.csv"


def units(df: pd.DataFrame) -> pd.DataFrame:
    """원자료를 글 단위(unit_id, 제목, 게시일, 댓글 수)로 묶는다."""
    is_post = df["doc_type"] == "post"
    posts = df[is_post].assign(unit_id=df["doc_id"], unit_title=df["title"], unit_date=df["created_at"])
    child = df[~is_post].assign(unit_id=df["parent_id"], unit_title=df["src_title"], unit_date=df["src_published_at"])
    if not posts.empty:  # 커뮤니티 댓글은 src_title이 비어 있을 수 있어 본글 제목을 쓴다
        posts = posts.drop_duplicates("unit_id")
        title_of = posts.set_index("unit_id")["unit_title"]
        date_of = posts.set_index("unit_id")["unit_date"]
        child["unit_title"] = child["unit_title"].where(child["unit_title"] != "", child["unit_id"].map(title_of))
        child["unit_date"] = child["unit_date"].where(child["unit_date"] != "", child["unit_id"].map(date_of))
    both = pd.concat([posts, child])
    both["unit_date"] = both["unit_date"].fillna("").astype(str).str[:10]
    return (both.groupby(["platform", "company", "unit_id"], as_index=False)
            .agg(unit_title=("unit_title", "first"), unit_date=("unit_date", "first"), n_docs=("doc_id", "size")))


def flag(row: pd.Series) -> str:
    """글 하나의 주제 표시를 정한다."""
    t, c = str(row["unit_title"]), row["company"]
    co = CONFIG["companies"][c]
    names = [co["name_ko"], *co.get("aliases", [])]
    has_name = any(n.lower() in t.lower() for n in names)  # 유튜브 제목의 "kt"도 잡는다
    core = bool(CORE.search(t))
    if not core and row["unit_date"] and row["unit_date"] < d0(c).isoformat():
        return "사고전_무관"
    if not has_name and re.search(TF["other_companies"][c], t):
        return "다른기업"
    if not core and not (has_name and RESP.search(t)):
        return "확인필요"
    return ""


def main() -> None:
    """raw/ 아래 모든 CSV를 읽어 topic_flags.csv를 만들고 요약을 출력한다."""
    files = sorted((DATA / "raw").glob("*/*.csv"))
    files = [f for f in files if not f.name.startswith("EXAMPLE")]
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"]) for f in files], ignore_index=True)
    u = units(df)
    u["flag"] = u.apply(flag, axis=1)
    u["manual_keep"] = ""
    if OUT.exists():
        old = pd.read_csv(OUT, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
        # 같은 기사가 여러 기업 파일에 걸릴 수 있어 기업과 글 ID를 함께 키로 쓴다
        keep = old.set_index(["company", "unit_id"])["manual_keep"]
        u["manual_keep"] = pd.Series(list(zip(u["company"], u["unit_id"])), index=u.index).map(keep).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    u.sort_values(["platform", "company", "unit_date"]).to_csv(OUT, index=False, encoding=CONFIG["encoding"])
    s = u.assign(flag=u["flag"].replace("", "주제맞음")).pivot_table(
        index=["platform", "company"], columns="flag", values="n_docs", aggfunc="sum", fill_value=0)
    print(s.to_string())
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
