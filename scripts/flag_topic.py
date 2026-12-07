"""원자료에 주제 표시를 붙인다. 모든 플랫폼에 같은 기준을 쓰고, 원자료는 바꾸지 않는다.

판정 단위는 글이다 (뉴스는 기사, 블로그와 보배드림은 본글, 유튜브는 영상). 댓글과 답글은
parent_id를 거슬러 올라가 자기 글(root)의 표시를 따른다.

표시 (config/study.json의 topic_filter), 위에서부터 먼저 걸리는 것:
- 다른기업: 제목에 이 기업 이름은 없고 다른 기업 이름이 있다 (예: KT 파일에 걸린 쿠팡 유출 기사).
- 광고: 뉴스가 아닌 글 중 제목에 판매, 혜택, 후기 같은 표현(promo_title_regex)이 있고
  유출, 보상, 탈퇴 같은 말(promo_override_regex)은 없다. 이 중 본문에서 유출과 보상이 함께 나오면(comp_review_regex) 보상후기
  (예: 쿠팡 보상 쿠폰으로 산 화장품 후기). 둘 다 relevant=0이지만 보상후기는 따로 분석할 수 있다.
  유튜브는 제목에 강한 사고어(youtube_core_regex)가 있으면 광고로 보지 않는다. 상품 쇼츠(hard_ad_regex)는 예외.
- 빈칸(주제 맞음): 제목에 사고 핵심어(core_regex)가 있다.
- 빈칸(주제 맞음): D0 이후 글이고 제목에 "기업명 + 대응어(response_regex)"가 있다.
- 빈칸(주제 맞음): D0 이후 글이고 제목이나 본문에 기업명이 있으며, 본문에 사고어(body_regex)가
  본문 길이에 맞는 횟수(body_min_hits) 이상 나온다.
- 빈칸(주제 맞음): 뉴스가 아닌 D0 이후 글 중 댓글에 사고어가 충분히 나온다 (comment_evidence).
  본문이 이미지뿐인 커뮤니티 글을 위한 규칙이다.
- 사고전_무관: 위에 안 걸린 D0 전 글.
- 확인필요: 본문이 없는 뉴스 기사 중 위에 안 걸린 글. 사람이 manual_keep을 적는다.
- 무관: 본문이 있는 플랫폼에서 위에 안 걸린 글.

manual_keep(1 또는 0)을 적으면 표시보다 우선하고, 다음 실행 때도 유지된다.
결과: DATA/processed/topic_flags.csv (글 단위), 요약은 화면에 댓글을 포함한 행 수로 출력.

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
BODY = re.compile(TF["body_regex"])
PROMO = re.compile(TF["promo_title_regex"], re.IGNORECASE)
PROMO_OVERRIDE = re.compile(TF["promo_override_regex"])
COMP_REVIEW = re.compile(TF["comp_review_regex"])
YT_CORE = re.compile(TF["youtube_core_regex"])
HARD_AD = re.compile(TF["hard_ad_regex"])
OUT = DATA / "processed" / "topic_flags.csv"
RELEVANT = {""}


def root_ids(df: pd.DataFrame) -> pd.Series:
    """각 행의 최상위 글 ID를 돌려준다. 답글은 상위 댓글을 거쳐 본글까지 올라간다.

    뉴스 댓글처럼 본글(기사)이 원자료에 없으면 parent_id가 곧 최상위 글 ID다.
    """
    parent = dict(zip(df["doc_id"], df["parent_id"]))
    out = []
    for doc, par in zip(df["doc_id"], df["parent_id"]):
        cur, seen = (doc if par == "" else par), set()
        while parent.get(cur, "") != "" and cur not in seen:
            seen.add(cur)
            cur = parent[cur]
        out.append(cur)
    return pd.Series(out, index=df.index)


def units(df: pd.DataFrame) -> pd.DataFrame:
    """기업 파일마다 원자료를 글 단위(unit_id, 제목, 본문, 게시일, 행 수)로 묶는다."""
    parts = []
    for _, g in df.groupby(["platform", "company"]):
        g = g.assign(unit_id=root_ids(g))
        posts = g[g["doc_type"] == "post"].drop_duplicates("doc_id").set_index("doc_id")
        agg = (g.groupby(["platform", "company", "unit_id"], as_index=False)
               .agg(src_title=("src_title", "first"), src_date=("src_published_at", "first"),
                    first_date=("created_at", "min"), n_docs=("doc_id", "size")))
        kids = g[g["doc_type"] != "post"]
        hit = kids["text"].str.contains(BODY).groupby(kids["unit_id"]).agg(["sum", "size"])
        agg["n_kids"] = agg["unit_id"].map(hit["size"]).fillna(0).astype(int)
        agg["kid_hits"] = agg["unit_id"].map(hit["sum"]).fillna(0).astype(int)
        post_of = lambda col: agg["unit_id"].map(posts[col]).astype(object)  # noqa: E731  뉴스는 본글이 없다
        agg["unit_title"] = post_of("title").fillna(agg["src_title"])
        agg["unit_text"] = post_of("text").fillna("")
        agg["unit_date"] = post_of("created_at").fillna(agg["src_date"].where(agg["src_date"] != "", agg["first_date"]))
        parts.append(agg)
    u = pd.concat(parts, ignore_index=True)
    u["unit_date"] = u["unit_date"].astype(str).str[:10]
    return u[["platform", "company", "unit_id", "unit_title", "unit_text", "unit_date", "n_docs", "n_kids", "kid_hits"]]


def has_name(text: str, company: str) -> bool:
    """기업 이름이나 별칭이 들어 있는지 본다. 유튜브 제목의 "kt"처럼 대소문자는 가리지 않는다."""
    co = CONFIG["companies"][company]
    for name in [co["name_ko"], *co.get("aliases", [])]:
        pattern = re.escape(name)
        if name.isascii():  # SKT, KTX 안의 KT는 세지 않는다 (crawlers/bobae.py와 같은 규칙)
            pattern = f"(?<![A-Za-z]){pattern}(?![A-Za-z])"
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def body_hits_needed(body: str) -> int:
    """본문 길이에 따라 사고어가 몇 번 나와야 주제에 맞다고 볼지 정한다. 짧은 커뮤니티 글은 1번이면 된다."""
    m = TF["body_min_hits"]
    return m["300"] if len(body) < 300 else m["1000"] if len(body) < 1000 else m["long"]


def flag(row: pd.Series) -> str:
    """글 하나의 주제 표시를 정한다."""
    t, body, c = str(row["unit_title"]), str(row["unit_text"]), row["company"]
    after_d0 = bool(row["unit_date"]) and row["unit_date"] >= d0(c).isoformat()
    name_t = has_name(t, c)
    if not name_t and re.search(TF["other_companies"][c], t):
        return "다른기업"
    # 유튜브 제목은 뉴스 묶음과 해시태그가 많아("알뜰폰", "MBK파트너스") 강한 사고어가 있으면 광고로 보지 않는다.
    # 단 "보안 꿀템", "해킹 방지" 같은 상품 쇼츠는 그대로 광고로 둔다
    if row["platform"] == "YOUTUBE" and YT_CORE.search(t) and not HARD_AD.search(t):
        return ""
    # 블로그, 보배드림, 유튜브: 판매, 혜택 표현이 있고 유출, 보상, 탈퇴 같은 말이 없으면 광고 (예: 홈캠 해킹 걱정 → 홈캠 판매)
    if row["platform"] != "NNEWS" and PROMO.search(t) and not PROMO_OVERRIDE.search(t):
        # 보상 쿠폰으로 산 물건 후기처럼 본문이 사고를 말하면 따로 표시한다 (보상 전략에 대한 반응으로 볼 수 있다)
        return "보상후기" if COMP_REVIEW.search(body) else "광고"
    if CORE.search(t):
        return ""
    if after_d0 and name_t and RESP.search(t):
        return ""
    if after_d0 and body and has_name(t + " " + body, c) and len(BODY.findall(body)) >= body_hits_needed(body):
        return ""
    ce = TF["comment_evidence"]
    if (row["platform"] != "NNEWS" and after_d0 and row["kid_hits"] >= ce["min_count"]
            and row["kid_hits"] >= ce["min_share"] * row["n_kids"]):
        return ""
    if not after_d0:
        return "사고전_무관"
    return "확인필요" if row["platform"] == "NNEWS" else "무관"


def is_relevant(u: pd.DataFrame) -> pd.Series:
    """manual_keep이 있으면 그 값을, 없으면 표시가 빈칸인지를 돌려준다."""
    auto = u["flag"].isin(RELEVANT)
    return auto.where(u["manual_keep"] == "", u["manual_keep"] == "1")


def main() -> None:
    """raw/ 아래 모든 CSV를 읽어 topic_flags.csv를 만들고 요약을 출력한다."""
    files = [f for f in sorted((DATA / "raw").glob("*/*.csv")) if not f.name.startswith("EXAMPLE")]
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"]) for f in files],
                   ignore_index=True)
    u = units(df)
    u["flag"] = u.apply(flag, axis=1)
    u["manual_keep"] = ""
    if OUT.exists():
        old = pd.read_csv(OUT, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
        # 같은 기사가 여러 기업 파일에 걸릴 수 있어 기업과 글 ID를 함께 키로 쓴다
        keep = old.set_index(["company", "unit_id"])["manual_keep"]
        u["manual_keep"] = pd.Series(list(zip(u["company"], u["unit_id"])), index=u.index).map(keep).fillna("")
    u["relevant"] = is_relevant(u).astype(int)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    (u.drop(columns="unit_text").sort_values(["platform", "company", "unit_date"])
     .to_csv(OUT, index=False, encoding=CONFIG["encoding"]))
    s = u.assign(flag=u["flag"].replace("", "주제맞음")).pivot_table(
        index=["platform", "company"], columns="flag", values="n_docs", aggfunc="sum", fill_value=0)
    s["남는 비율"] = (u.groupby(["platform", "company"]).apply(
        lambda g: g.loc[g["relevant"] == 1, "n_docs"].sum() / g["n_docs"].sum()) * 100).round(1)
    print(s.to_string())
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
