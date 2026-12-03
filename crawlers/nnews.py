"""C1 네이버 뉴스 댓글 수집기 (Selenium).

기업, 날짜마다 네이버 뉴스 검색의 기간을 그날 하루로 걸어 관련도순 상위 네이버뉴스 기사를 고르고,
기사 댓글 페이지를 최신순으로 열어 "더보기"를 눌러 가며 댓글을 모은다.
공개 페이지를 브라우저로 렌더링해 읽기만 하고 내부 API를 직접 호출하지 않는다.

사용 예:
    python crawlers/nnews.py --company COUPANG --pilot             # D0 ~ D+7 파일럿
    python crawlers/nnews.py --company COUPANG                     # 전체 기간 (D-21 ~ D+180)
    python crawlers/nnews.py --company KT --start 2025-09-01 --end 2025-09-30
    python crawlers/nnews.py --company KT --dates dates.txt        # 지정 날짜만 하루 10개로 추가 수집
진행 상황은 WEBTEXT_DATA_ROOT/progress/ 에 저장되므로 끊겨도 같은 명령으로 이어서 돈다.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.parse
from datetime import date, datetime, timedelta
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.common.by import By

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, author_hash, collect_range, d0, queries, save_raw  # noqa: E402

PLATFORM = "NNEWS"
QUOTA = CONFIG["quota"][PLATFORM]
DELAY = CONFIG["politeness"]
RELEVANT = re.compile(CONFIG["relevance_regex"])
ARTICLE_RE = re.compile(r"n\.news\.naver\.com/mnews/article/(\d{3})/(\d{10})")
SEARCH_URL = ("https://search.naver.com/search.naver?where=news&query={q}&sort=0&pd=3"
              "&ds={d1}&de={d1}&nso=so:r,p:from{d2}to{d2},a:all")
PROGRESS = DATA / "progress"

ARTICLE_JS = r"""
const m = n => (document.querySelector(`meta[property="${n}"]`) || {}).content || '';
const ts = document.querySelector('[data-date-time]');
return {
  title: (document.querySelector('#title_area') || {}).textContent || m('og:title'),
  press: (document.querySelector('.media_end_head_top_logo img') || {}).alt || m('og:article:author').split('|')[0].trim(),
  published: ts ? ts.getAttribute('data-date-time') : '',
  body: ((document.querySelector('#dic_area') || {}).innerText || '').slice(0, 3000),
};
"""

# 댓글 li 의 data-info 에 댓글 번호, 삭제 여부, 등록 시각이 들어 있다.
COMMENTS_JS = r"""
const pick = (s, k) => { const m = s.match(new RegExp(k + ":'?([^,']*)'?")); return m ? m[1] : null; };
return [...document.querySelectorAll('li.u_cbox_comment')].map(li => {
  const info = li.getAttribute('data-info') || '';
  const uid = (li.className.match(/_user_id_no_(\S+)/) || [])[1] || '';
  const t = s => { const e = li.querySelector(s); return e ? e.textContent.trim() : ''; };
  return {
    no: pick(info, 'commentNo'), deleted: pick(info, 'deleted'), visible: pick(info, 'visible'),
    level: pick(info, 'replyLevel'), reg: pick(info, 'regTime'), uid: uid, nick: t('.u_cbox_nick'),
    text: (li.querySelector('.u_cbox_contents') || {}).innerText || '',
    cleanbot: li.innerText.includes('클린봇이 부적절한 표현을 감지한 댓글입니다'),
    likes: t('.u_cbox_cnt_recomm'), dislikes: t('.u_cbox_cnt_unrecomm'), replies: t('.u_cbox_reply_cnt'),
  };
});
"""


def make_driver(headful: bool) -> webdriver.Chrome:
    """크롬 드라이버를 만든다."""
    opts = webdriver.ChromeOptions()
    if not headful:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1366,2000")
    opts.add_argument("--lang=ko-KR")
    return webdriver.Chrome(options=opts)


def nap() -> None:
    """요청 사이에 1~2초 쉰다."""
    time.sleep(random.uniform(DELAY["min_delay_sec"], DELAY["max_delay_sec"]))


def search_articles(driver: webdriver.Chrome, query: str, day: date) -> list[tuple[str, str]]:
    """그날 하루로 기간을 건 검색 결과에서 네이버뉴스 기사 (언론사ID, 기사ID)를 순서대로 돌려준다."""
    url = SEARCH_URL.format(q=urllib.parse.quote(query), d1=day.strftime("%Y.%m.%d"), d2=day.strftime("%Y%m%d"))
    driver.get(url)
    time.sleep(2.5)
    hrefs = driver.execute_script("return [...document.querySelectorAll('a')].map(a => a.href)")
    out = []
    for h in hrefs:
        m = ARTICLE_RE.search(h or "")
        if m and m.groups() not in out:
            out.append(m.groups())
    return out


def candidates(driver: webdriver.Chrome, company: str, day: date) -> list[tuple[tuple[str, str], str]]:
    """검색어별 결과를 번갈아 섞어 (기사, 찾은 검색어) 후보 목록을 만든다. 관련도 상위가 앞에 온다."""
    lists = []
    for q in queries(company):
        lists.append((q, search_articles(driver, q, day)))
        nap()
    out, seen = [], set()
    for i in range(max((len(v) for _, v in lists), default=0)):
        for q, v in lists:
            if i < len(v) and v[i] not in seen:
                seen.add(v[i])
                out.append((v[i], q))
    return out


def article_ok(meta: dict, company: str) -> bool:
    """기사 제목에 사고 관련어가 있고, 제목이나 본문에 기업명이 있고, 제외어가 없으면 통과."""
    c = CONFIG["companies"][company]
    title = meta.get("title") or ""
    if any(x in title for x in c["exclude"]):
        return False
    return bool(RELEVANT.search(title)) and c["name_ko"] in (title + meta.get("body", ""))


def load_comments(driver: webdriver.Chrome, oid: str, aid: str) -> tuple[list[dict], str]:
    """댓글 페이지를 최신순으로 열고 상한까지 "더보기"를 누른 뒤 댓글과 전체 댓글 수를 돌려준다."""
    driver.get(f"https://n.news.naver.com/mnews/article/comment/{oid}/{aid}")
    time.sleep(2.5)
    total = driver.execute_script("return (document.querySelector('.u_cbox_count') || {}).textContent || ''")
    if not total or total.strip() == "0":
        return [], total.strip()
    sort = driver.find_elements(By.CSS_SELECTOR, "a[data-param=new]")
    if sort:
        driver.execute_script("arguments[0].click()", sort[0])
        time.sleep(1.5)
    limit = QUOTA["max_comments_per_article"]
    while driver.execute_script("return document.querySelectorAll('li.u_cbox_comment').length") < limit:
        more = driver.find_elements(By.CSS_SELECTOR, ".u_cbox_btn_more")
        if not more or not more[0].is_displayed():
            break
        driver.execute_script("arguments[0].click()", more[0])
        time.sleep(random.uniform(1.0, 1.5))
    return driver.execute_script(COMMENTS_JS)[:limit], total.replace(",", "").strip()


def to_rows(raw: list[dict], company: str, query: str, oid: str, aid: str, meta: dict, total: str,
            lo: date, hi: date) -> list[dict]:
    """화면에서 읽은 댓글을 공통 칼럼 행으로 바꾼다. 삭제, 클린봇, 수집 기간 밖 댓글은 뺀다."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    parent = f"{PLATFORM}_{oid}_{aid}"
    rows = []
    for c in raw:
        if c["deleted"] == "true" or c["visible"] == "false" or c["cleanbot"] or not c["text"].strip() or not c["reg"]:
            continue
        created = datetime.fromisoformat(c["reg"].replace("+0900", "+09:00")).strftime("%Y-%m-%d %H:%M")
        if not (lo.isoformat() <= created[:10] <= hi.isoformat()):
            continue
        rows.append({
            "doc_id": f"{parent}_c{c['no']}", "platform": PLATFORM, "company": company, "query": query,
            "doc_type": "comment", "parent_id": parent,
            "url": f"https://n.news.naver.com/mnews/article/comment/{oid}/{aid}",
            "title": "", "text": " ".join(c["text"].split()), "created_at": created, "date_precision": "minute",
            "likes": c["likes"], "dislikes": c["dislikes"], "n_replies": c["replies"] or "0",
            "author_hash": author_hash(c["uid"] or c["nick"]),
            "src_title": " ".join((meta.get("title") or "").split()), "src_press": meta.get("press", ""),
            "src_published_at": (meta.get("published") or "")[:16], "src_comment_total": total,
            "collected_at": now,
        })
    return rows


def load_progress(company: str) -> dict:
    """이미 끝낸 날짜와 이미 수집한 기사 목록을 불러온다."""
    p = PROGRESS / f"nnews_{company}.json"
    return json.loads(p.read_text()) if p.exists() else {"done_days": [], "articles": []}


def save_progress(company: str, prog: dict) -> None:
    """진행 상황을 저장한다."""
    PROGRESS.mkdir(parents=True, exist_ok=True)
    (PROGRESS / f"nnews_{company}.json").write_text(json.dumps(prog, ensure_ascii=False))


def log_failure(company: str, day: date, what: str, err: Exception) -> None:
    """실패한 날짜나 기사를 기록한다."""
    PROGRESS.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS / f"nnews_{company}_failures.tsv", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M}\t{day}\t{what}\t{type(err).__name__}: {str(err)[:200]}\n")


def run(company: str, days: list[date], per_day_override: int | None, headful: bool, tag: str) -> None:
    """날짜 목록을 돌며 기사를 고르고 댓글을 저장한다."""
    lo, hi = collect_range(company)
    prog = load_progress(company)
    done_key = lambda d: f"{tag}:{d.isoformat()}"  # noqa: E731
    seen = set(prog["articles"])
    driver = make_driver(headful)
    n_articles = 0
    try:
        for day in days:
            if done_key(day) in prog["done_days"]:
                continue
            d_n = (day - d0(company)).days
            quota = per_day_override or (QUOTA["articles_per_day_early"] if d_n <= QUOTA["early_until_day"]
                                         else QUOTA["articles_per_day_late"])
            t0, rows, picked = time.time(), [], 0
            try:
                cands = candidates(driver, company, day)
            except WebDriverException as e:
                log_failure(company, day, "search", e)
                driver.quit()
                driver = make_driver(headful)
                continue
            for (oid, aid), q in cands:
                if picked >= quota:
                    break
                key = f"{oid}/{aid}"
                if key in seen:
                    continue
                try:
                    driver.get(f"https://n.news.naver.com/mnews/article/{oid}/{aid}")
                    time.sleep(1.5)
                    meta = driver.execute_script(ARTICLE_JS)
                    seen.add(key)
                    if not article_ok(meta, company):
                        continue
                    nap()
                    raw, total = load_comments(driver, oid, aid)
                    rows += to_rows(raw, company, q, oid, aid, meta, total, lo, hi)
                    picked += 1
                    n_articles += 1
                    nap()
                except WebDriverException as e:
                    log_failure(company, day, key, e)
                    driver.quit()
                    driver = make_driver(headful)
                if n_articles and n_articles % 40 == 0:
                    driver.quit()
                    driver = make_driver(headful)
            if rows:
                save_raw(rows, PLATFORM, company)
            prog["done_days"].append(done_key(day))
            prog["articles"] = sorted(seen)
            save_progress(company, prog)
            print(f"{company} {day} (D{d_n:+d}) 기사 {picked}/{quota}, 댓글 {len(rows):,}, {time.time() - t0:.0f}초", flush=True)
    finally:
        driver.quit()


def main() -> None:
    """명령행 인자를 읽어 수집을 시작한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", required=True, choices=list(CONFIG["companies"]))
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--pilot", action="store_true", help="D0 ~ D+7만")
    ap.add_argument("--dates", help="날짜 목록 파일(한 줄에 YYYY-MM-DD). 그 날짜만 하루 10개로 추가 수집")
    ap.add_argument("--headful", action="store_true")
    a = ap.parse_args()

    if a.dates:
        days = [date.fromisoformat(s.strip()) for s in Path(a.dates).read_text().split() if s.strip()]
        run(a.company, days, QUOTA["articles_per_day_early"], a.headful, "extra")
        return
    lo, hi = collect_range(a.company)
    if a.pilot:
        lo, hi = d0(a.company), d0(a.company) + timedelta(days=7)
    lo = date.fromisoformat(a.start) if a.start else lo
    hi = date.fromisoformat(a.end) if a.end else hi
    days = [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]
    run(a.company, days, None, a.headful, "main")


if __name__ == "__main__":
    main()
