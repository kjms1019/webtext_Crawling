"""모든 수집기가 같이 쓰는 저장 형식과 도구.

수집기는 이 모듈의 RAW_COLUMNS 순서대로 CSV를 저장하고, 닉네임은 author_hash()로만 남긴다.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "study.json").read_text(encoding="utf-8"))
DATA = Path(os.environ.get("WEBTEXT_DATA_ROOT", ROOT / "data"))

RAW_COLUMNS = [
    "doc_id", "platform", "company", "query", "doc_type", "parent_id", "url", "title", "text",
    "created_at", "date_precision", "likes", "dislikes", "n_replies", "author_hash",
    "src_title", "src_press", "src_published_at", "src_comment_total", "collected_at",
]
PLATFORMS = list(CONFIG["platforms"])
COMPANIES = list(CONFIG["companies"])
DOC_TYPES = ["post", "comment", "reply"]
TIME_FMT = "%Y-%m-%d %H:%M"


def d0(company: str) -> date:
    """기업의 기준일(D0)을 돌려준다."""
    return date.fromisoformat(CONFIG["companies"][company]["d0"])


def collect_range(company: str) -> tuple[date, date]:
    """수집할 첫날과 마지막 날(D-21 ~ D+180)을 돌려준다."""
    w = CONFIG["window"]
    base = d0(company)
    return base + timedelta(days=w["collect_from_day"]), base + timedelta(days=w["collect_to_day"])


def queries(company: str) -> list[str]:
    """기업명 + 공통 검색어, 기업명 + 추가 검색어 목록을 만든다."""
    c = CONFIG["companies"][company]
    return [f'{c["name_ko"]} {t}' for t in CONFIG["query_terms"]] + [f'{c["name_ko"]} {c["extra_query"]}']


def author_hash(nickname: str | None) -> str:
    """닉네임을 팀 공용 SALT와 함께 SHA-256으로 바꾼다. 닉네임 원문은 어디에도 저장하지 않는다."""
    if not nickname:
        return ""
    salt = os.environ.get("TEAM_SALT")
    if not salt:
        raise RuntimeError("환경변수 TEAM_SALT가 없습니다. .env를 확인하세요.")
    return hashlib.sha256((salt + nickname.strip()).encode("utf-8")).hexdigest()


def to_kst(label: str, now: datetime | None = None) -> tuple[str, str]:
    """화면에 보이는 작성 시각을 ("YYYY-MM-DD HH:MM", 정밀도)로 바꾼다.

    "3시간 전", "어제", "2일 전", "2025.09.18. 14:05", "2025-09-18", "09-18 14:05" 같은 표기를 처리한다.
    시각을 알 수 없으면 00:00으로 두고 정밀도를 "day"로 돌려준다.
    """
    now = now or datetime.now()
    s = label.strip()
    m = re.fullmatch(r"(\d+)\s*(초|분|시간|일)\s*전", s)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = {"초": timedelta(seconds=n), "분": timedelta(minutes=n), "시간": timedelta(hours=n), "일": timedelta(days=n)}[unit]
        t = now - delta
        if unit == "일":
            return t.strftime("%Y-%m-%d 00:00"), "day"
        return t.strftime(TIME_FMT), "minute"
    if s in ("방금", "방금 전"):
        return now.strftime(TIME_FMT), "minute"
    if s == "어제":
        return (now - timedelta(days=1)).strftime("%Y-%m-%d 00:00"), "day"
    m = re.fullmatch(r"(\d{4})[.\-/]\s*(\d{1,2})[.\-/]\s*(\d{1,2})\.?(?:\s+(?:(오전|오후)\s*)?(\d{1,2}):(\d{2})(?::\d{2})?)?", s)
    if m:
        y, mo, d, ampm, hh, mm = m.groups()
        if hh is None:
            return f"{int(y):04d}-{int(mo):02d}-{int(d):02d} 00:00", "day"
        h = int(hh) % 12 + (12 if ampm == "오후" else 0) if ampm else int(hh)
        return f"{int(y):04d}-{int(mo):02d}-{int(d):02d} {h:02d}:{int(mm):02d}", "minute"
    m = re.fullmatch(r"(\d{1,2})[.\-/](\d{1,2})\.?\s+(\d{1,2}):(\d{2})", s)
    if m:
        mo, d, hh, mm = map(int, m.groups())
        return f"{now.year:04d}-{mo:02d}-{d:02d} {hh:02d}:{mm:02d}", "minute"
    raise ValueError(f"작성 시각을 해석하지 못했습니다: {label!r}")


def raw_path(platform: str, company: str) -> Path:
    """원자료 CSV 경로(data/raw/{PLATFORM}/{COMPANY}_{PLATFORM}.csv)를 돌려준다."""
    p = DATA / "raw" / platform / f"{company}_{platform}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_raw(rows: list[dict], platform: str, company: str) -> Path:
    """행 목록을 공통 칼럼 순서로 이어 붙여 저장한다. 같은 doc_id는 한 번만 남긴다."""
    path = raw_path(platform, company)
    new = pd.DataFrame(rows).reindex(columns=RAW_COLUMNS).fillna("").astype(str)
    if path.exists():
        old = pd.read_csv(path, dtype=str, encoding=CONFIG["encoding"], keep_default_na=False)
        new = pd.concat([old, new])
    new = new.drop_duplicates("doc_id", keep="first")
    new.to_csv(path, index=False, encoding=CONFIG["encoding"])
    return path
