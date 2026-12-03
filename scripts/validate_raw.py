"""원자료 CSV가 공통 형식을 지켰는지 검사한다.

사용법:
    python scripts/validate_raw.py                  # data/raw 아래 모든 CSV
    python scripts/validate_raw.py path/to/a.csv    # 특정 파일만
문제가 하나라도 있으면 종료 코드 1을 돌려준다.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import (  # noqa: E402
    COMPANIES, CONFIG, DATA, DOC_TYPES, PLATFORMS, RAW_COLUMNS, TIME_FMT, collect_range,
)

TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def check(path: Path) -> list[str]:
    """파일 하나를 검사해 문제 목록을 돌려준다. 빈 목록이면 통과다."""
    errs: list[str] = []
    try:
        df = pd.read_csv(path, dtype=str, encoding=CONFIG["encoding"], keep_default_na=False)
    except Exception as e:  # noqa: BLE001
        return [f"읽기 실패: {e}"]

    if list(df.columns) != RAW_COLUMNS:
        errs.append(f"칼럼 이름이나 순서가 다름: {list(df.columns)}")
        return errs
    if df.empty:
        return ["행이 없음"]

    for col, allowed in (("platform", PLATFORMS), ("company", COMPANIES), ("doc_type", DOC_TYPES),
                         ("date_precision", ["minute", "day"])):
        bad = sorted(set(df[col]) - set(allowed))
        if bad:
            errs.append(f"{col}에 허용되지 않은 값: {bad[:5]}")

    bad_time = df[~df["created_at"].str.match(TIME_RE)]
    if len(bad_time):
        errs.append(f"created_at 형식 오류 {len(bad_time)}건 (예: {bad_time['created_at'].iloc[0]!r})")

    dup = df["doc_id"].duplicated().sum()
    if dup:
        errs.append(f"doc_id 중복 {dup}건")

    empty_text = (df["text"].str.strip() == "").mean()
    if empty_text > 0.02:
        errs.append(f"본문이 빈 행 비율 {empty_text:.1%} (2% 초과)")

    h = df["author_hash"]
    bad_hash = h[(h != "") & ~h.str.match(HASH_RE)]
    if len(bad_hash):
        errs.append(f"author_hash가 해시 형식이 아님 {len(bad_hash)}건. 닉네임 원문이 들어갔는지 확인")

    comments = df[df["doc_type"].isin(["comment", "reply"])]
    if (comments["parent_id"] == "").any():
        errs.append(f"parent_id가 빈 댓글 {(comments['parent_id'] == '').sum()}건")

    for company, g in df.groupby("company"):
        if company not in COMPANIES:
            continue
        lo, hi = collect_range(company)
        t = pd.to_datetime(g["created_at"], format=TIME_FMT, errors="coerce")
        out = ((t < pd.Timestamp(lo)) | (t >= pd.Timestamp(hi + timedelta(days=1)))).sum()
        if out:
            errs.append(f"{company}: 수집 기간({lo}~{hi}) 밖의 글 {out}건")
    return errs


def summary(path: Path) -> str:
    """통과한 파일의 건수와 기간을 한 줄로 요약한다."""
    df = pd.read_csv(path, dtype=str, encoding=CONFIG["encoding"], keep_default_na=False)
    t = pd.to_datetime(df["created_at"], format=TIME_FMT, errors="coerce")
    kinds = ", ".join(f"{k} {v:,}" for k, v in df["doc_type"].value_counts().items())
    return f"{len(df):,}행 ({kinds}), {t.min():%Y-%m-%d} ~ {t.max():%Y-%m-%d}"


def main() -> None:
    """인자로 받은 파일이나 data/raw 아래 모든 CSV를 검사한다."""
    paths = [Path(p) for p in sys.argv[1:]] or sorted((DATA / "raw").rglob("*.csv"))
    if not paths:
        print("검사할 CSV가 없습니다.")
        sys.exit(1)
    failed = 0
    for p in paths:
        errs = check(p)
        if errs:
            failed += 1
            print(f"[실패] {p}")
            for e in errs:
                print(f"    {e}")
        else:
            print(f"[통과] {p}  {summary(p)}")
    print(f"\n{len(paths)}개 중 {len(paths) - failed}개 통과 ({datetime.now():%Y-%m-%d %H:%M})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
