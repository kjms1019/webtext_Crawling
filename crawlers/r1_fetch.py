"""R1 대응 발표: response_events.csv의 url을 열어 기사(원문) 본문을 저장하고 full_text 초안을 만든다.

사용법:
    python crawlers/r1_fetch.py fetch            # 본문을 events/r1_sources/{event_id}.txt로 저장 (이미 있으면 건너뜀)
    python crawlers/r1_fetch.py extract          # 저장한 본문에서 회사 측 발언을 뽑아 full_text 초안 채우기
    python crawlers/r1_fetch.py extract --force  # 이미 채운 full_text도 다시 채우기

- 로그인 없는 공개 페이지만 Selenium으로 렌더링해 읽고, 요청 사이 1~2초 쉰다.
- 본문 파일이 남아 있으면 다시 열지 않으므로 끊겨도 같은 명령으로 이어서 돈다.
- extract는 [전문] 블록이 있으면 그 블록을, 없으면 따옴표 안 직접 인용만 모은다.
  기자 문장이 섞이거나 빠질 수 있으니 사람이 검수한다.
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.common.by import By

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402

ENC = CONFIG["encoding"]
DELAY = CONFIG["politeness"]
EVENTS = DATA / "events" / "response_events.csv"
SRC = DATA / "events" / "r1_sources"

# 언론사별 본문 영역. 못 찾으면 가장 긴 텍스트 블록을 쓴다.
BODY_SELECTORS = [
    "#articleBody", "#article-view-content-div", "#articleText", "#article_body", "#articeBody",
    "#newsct_article", "#dic_area", "#news_body_area", "#textBody", "#article_txt",
    ".article_body", ".article-body", ".news_cnt_detail_wrap", ".view_con", ".article_view",
    ".news_view", ".article_txt", ".viewConts", ".art_txt", "[itemprop='articleBody']",
    "article", ".content",
]


def make_driver() -> webdriver.Chrome:
    """헤드리스 크롬을 띄운다."""
    opts = webdriver.ChromeOptions()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1366,2000")
    opts.add_argument("--lang=ko-KR")
    return webdriver.Chrome(options=opts)


def page_text(driver: webdriver.Chrome) -> tuple[str, str]:
    """본문 영역의 텍스트와 그 선택자를 돌려준다."""
    best, how = "", ""
    for sel in BODY_SELECTORS:
        for el in driver.find_elements(By.CSS_SELECTOR, sel):
            t = el.text.strip()
            if len(t) > len(best):
                best, how = t, sel
        if len(best) > 300:
            return best, how
    return best or driver.find_element(By.TAG_NAME, "body").text, how or "body"


def fetch(events: pd.DataFrame) -> None:
    """각 이벤트 url을 열어 본문을 파일로 저장한다."""
    SRC.mkdir(parents=True, exist_ok=True)
    todo = [e for e in events.itertuples() if e.url and not (SRC / f"{e.event_id}.txt").exists()]
    print(f"가져올 페이지 {len(todo)}개")
    if not todo:
        return
    driver = make_driver()
    try:
        for e in todo:
            try:
                driver.get(e.url)
                time.sleep(2.5)
                text, how = page_text(driver)
                title = driver.title
            except WebDriverException as ex:
                print(f"[실패] {e.event_id} {type(ex).__name__}")
                continue
            head = f"URL: {e.url}\nTITLE: {title}\nSELECTOR: {how}\nFETCHED: {datetime.now():%Y-%m-%d %H:%M}\n\n"
            (SRC / f"{e.event_id}.txt").write_text(head + text, encoding="utf-8")
            print(f"[저장] {e.event_id} {len(text):,}자 ({how})")
            time.sleep(random.uniform(DELAY["min_delay_sec"], DELAY["max_delay_sec"]))
    finally:
        driver.quit()


QUOTE_RE = re.compile(r"[\"“]([^\"“”]{8,}?)[\"”]")
FULLTEXT_RE = re.compile(r"\[?\s*(?:사과문|입장문|발표문|보도자료)?\s*전문\s*\]?")


def extract_one(body: str) -> tuple[str, str]:
    """본문에서 회사 측 발언을 뽑는다. (텍스트, 방법)"""
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    for i, l in enumerate(lines):
        if FULLTEXT_RE.fullmatch(l) or l in ("<전문>", "[전문]", "(전문)", "■ 전문", "다음은 전문."):
            block = [x for x in lines[i + 1:] if not re.search(r"기자\s*\S*@|무단\s*전재|저작권|ⓒ|©", x)]
            if block:
                return "\n".join(block), "전문"
    quotes = []
    for q in QUOTE_RE.findall(body):
        q = q.strip()
        if q not in quotes:
            quotes.append(q)
    return "\n".join(quotes), "인용"


def extract(events: pd.DataFrame, force: bool) -> pd.DataFrame:
    """저장한 본문으로 full_text 초안을 채운다."""
    stats = []
    for i, e in events.iterrows():
        f = SRC / f"{e.event_id}.txt"
        if not f.exists():
            stats.append((e.event_id, "본문 없음", 0))
            continue
        if e.full_text.strip() and not force:
            stats.append((e.event_id, "기존 유지", len(e.full_text)))
            continue
        body = f.read_text(encoding="utf-8").split("\n\n", 1)[-1]
        text, how = extract_one(body)
        events.at[i, "full_text"] = text
        stats.append((e.event_id, how, len(text)))
    for eid, how, n in stats:
        print(f"{eid:15s} {how:6s} {n:>6,}자")
    return events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "extract"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    events = pd.read_csv(EVENTS, dtype=str, encoding=ENC, keep_default_na=False)
    if args.step == "fetch":
        fetch(events)
        return
    backup = EVENTS.with_name(f"response_events.backup_{datetime.now():%Y%m%d_%H%M%S}.csv")
    shutil.copy(EVENTS, backup)
    extract(events, args.force).to_csv(EVENTS, index=False, encoding=ENC)
    print(f"저장: {EVENTS} (백업 {backup.name})")


if __name__ == "__main__":
    main()
