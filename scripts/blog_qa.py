"""블로그 원자료(BLOG)의 날짜별 품질을 점검하고 사람이 볼 부분을 골라 준다.

사용법:
    python scripts/blog_qa.py --company COUPANG     # 한 기업
    python scripts/blog_qa.py                       # 수집된 모든 기업
결과는 화면과 WEBTEXT_DATA_ROOT/progress/blog_qa_{COMPANY}.md 에 남긴다.

보는 것:
- 날짜별 검색 결과 수, 후보 수, 저장 수, 실패 수 (수집기가 남긴 day_stats)
- 의심 글 비율: 제목에 사고 관련어(relevance_regex)가 없는 글. 관련 없는 글이 섞였을 가능성이 크다
- 경고: 검색 결과 0개(차단 의심), 하루 상한에 닿은 날(글을 다 못 담았을 수 있음),
        의심 글 비율이 높은 날, 아직 못 연 글
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, raw_path  # noqa: E402

PLATFORM = "BLOG"
# 사고가 커지면 제목에서 '유출' 대신 '사태', '청문회', 보상 '이용권' 같은 말로 부른다. 이런 글은 의심 글로 세지 않는다.
AFTERMATH = r"사태|사고|청문회|국정감사|국감|이용권|보상|피해|소송|과징금|조사|탈퇴|해지|탈팡|불매"
TITLE_REL = re.compile("|".join([CONFIG["relevance_regex"], CONFIG["quota"][PLATFORM]["prefilter_regex"], AFTERMATH]))
SUSPECT_WARN = 0.30   # 하루 10건 이상인데 의심 글이 이 비율을 넘으면 경고
MIN_N_FOR_WARN = 10


def report(company: str) -> tuple[str, list[str]]:
    """기업 하나의 점검 보고서(마크다운)와 경고 목록을 만든다."""
    path = raw_path(PLATFORM, company)
    prog_path = DATA / "progress" / f"blog_{company}.json"
    prog = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {}
    stats = prog.get("day_stats", {})
    df = (pd.read_csv(path, dtype=str, encoding=CONFIG["encoding"], keep_default_na=False)
          if path.exists() and path.stat().st_size else pd.DataFrame(columns=["created_at", "title"]))
    df["day"] = df["created_at"].str[:10]
    df["suspect"] = ~df["title"].str.contains(TITLE_REL)

    warns: list[str] = []
    lines = [f"# BLOG 품질 점검: {company}", "",
             f"- 저장된 글 {len(df):,}건, 끝낸 날짜 {len(prog.get('done_days', []))}일, "
             f"의심 글 {df['suspect'].mean():.0%}" if len(df) else f"- 저장된 글 0건", ""]
    lines += ["| 날짜 | 검색결과 | 후보 | 저장 | 실패 | 의심 | 비고 |", "|---|---|---|---|---|---|---|"]
    days = sorted(set(stats) | set(df["day"]))
    by_day = df.groupby("day")["suspect"].agg(["size", "mean"])
    for d in days:
        s = stats.get(d, {})
        n = int(by_day.loc[d, "size"]) if d in by_day.index else 0
        sus = float(by_day.loc[d, "mean"]) if d in by_day.index else 0.0
        notes = []
        if s and s.get("results", 1) == 0:
            notes.append("검색결과 0(차단 의심)")
        if s.get("capped"):
            notes.append("상한 도달")
        if n >= MIN_N_FOR_WARN and sus > SUSPECT_WARN:
            notes.append("의심 글 많음")
        if s.get("failed"):
            notes.append(f"실패 {s['failed']}")
        for note in notes:
            if note != "상한 도달":
                warns.append(f"{company} {d}: {note}")
        lines.append(f"| {d} | {s.get('results', '')} | {s.get('candidates', '')} | {n} | {s.get('failed', '')} | "
                     f"{sus:.0%} | {', '.join(notes)} |")

    capped = [d for d in days if stats.get(d, {}).get("capped")]
    if capped:
        lines += ["", f"상한(하루 {CONFIG['quota'][PLATFORM]['max_posts_per_day']}개)에 닿은 날 {len(capped)}일: "
                  + ", ".join(capped)]
    failed = prog.get("failed", {})
    if failed:
        warns.append(f"{company}: 못 연 글 {len(failed)}건")
        lines += ["", f"## 못 연 글 {len(failed)}건", ""]
        lines += [f"- {k} ({v.get('day')}, 시도 {v.get('tries')}회): {v.get('err', '')}" for k, v in list(failed.items())[:30]]
    sus_df = df[df["suspect"]]
    if len(sus_df):
        lines += ["", f"## 의심 글 제목 예시 (전체 {len(sus_df)}건 중 최대 40건)", ""]
        lines += [f"- {r.day} | {r.title[:80]}" for r in sus_df.sample(min(40, len(sus_df)), random_state=0).itertuples()]
    return "\n".join(lines) + "\n", warns


def main() -> None:
    """기업별 보고서를 만들고 경고를 출력한다. 경고가 있으면 종료 코드 1."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", choices=list(CONFIG["companies"]))
    a = ap.parse_args()
    companies = [a.company] if a.company else [c for c in CONFIG["companies"] if raw_path(PLATFORM, c).exists()]
    all_warns: list[str] = []
    for c in companies:
        md, warns = report(c)
        out = DATA / "progress" / f"blog_qa_{c}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(md.split("\n")[2])
        print(f"  보고서: {out}")
        all_warns += warns
    if all_warns:
        print("\n경고:")
        for w in all_warns:
            print(f"  - {w}")
    sys.exit(1 if all_warns else 0)


if __name__ == "__main__":
    main()
