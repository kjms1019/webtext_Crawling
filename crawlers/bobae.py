"""C3 보배드림 수집기 (Selenium). 운영자의 수집 허가를 받은 범위에서만 사용한다.

커뮤니티 통합검색에서 검색어(common.schema.queries)마다 최신순으로 내려가며 기간 안의 글을 고르고,
글 화면을 열어 본문(post), 댓글(comment), 대댓글(reply)을 저장한다.
기업명과 사고 관련어가 없거나 제외어가 있는 글은 저장하지 않는다 (nnews.py와 같은 기준).

사용 예:
    python crawlers/bobae.py --company COUPANG --start 2025-11-29 --end 2025-12-06
    python crawlers/bobae.py --company COUPANG --pilot        # D0 ~ D+7
본문에 글자가 없고 이미지나 영상만 있는 글은 text를 "[이미지]", "[동영상]"으로 남긴다.
진행 상황은 WEBTEXT_DATA_ROOT/progress/ 에 저장되므로 끊겨도 같은 명령으로 이어서 돈다 (검색은 끊긴 쪽부터).
접속 실패가 연속으로 나면 중단한다. 검색 쪽이 계속 비면 그 검색어는 "미완료"로 남기고 종료 코드 1로 끝난다.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import WebDriverException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, author_hash, collect_range, d0, queries, save_raw, to_kst  # noqa: E402

PLATFORM = "BOBAE"
BASE = "https://www.bobaedream.co.kr"
DELAY = CONFIG["politeness"]
RELEVANT = re.compile(CONFIG["relevance_regex"])
PROGRESS = DATA / "progress"
MAX_PAGES = 600
MAX_FAILS = CONFIG["quota"][PLATFORM]["max_consecutive_failures"]
PAGE_TRIES = 3

LIST_JS = r"""
return [...document.querySelectorAll('.search_Community li')].map(li => {
  const a = li.querySelector('dt a[href^="/view?code="]');
  const spans = [...li.querySelectorAll('dd.path span')].map(s => s.textContent.trim());
  return a ? {href: a.getAttribute('href'), board: spans[0] || '', date: spans[spans.length - 1] || ''} : null;
}).filter(Boolean);
"""

POST_JS = r"""
const t = s => { const e = document.querySelector(s); return e ? e.innerText.trim() : ''; };
const title = document.querySelector('.writerProfile dt');
const nick = document.querySelector('.writerProfile .nickName');
const comments = [...document.querySelectorAll('ul#cmt_reply > li')].map(li => {
  const body = li.querySelector('dd[id^="small_cmt_"]');
  if (!body) return null;
  const votes = li.querySelector('.updownbox') ? li.querySelector('.updownbox').textContent : '';
  return {
    id: body.id.replace('small_cmt_', ''), reply: li.classList.contains('re'), text: body.innerText,
    nick: (li.querySelector('.author') || {}).textContent || '',
    date: (li.querySelector('span.date') || {}).textContent || '',
    likes: (votes.match(/추천\s*([\d,]+)/) || [])[1] || '', dislikes: (votes.match(/반대\s*([\d,]+)/) || [])[1] || '',
  };
}).filter(Boolean);
// 글자 없이 이미지나 영상만 올린 글은 본문이 비므로 표시를 남긴다.
const box = document.querySelector('.bodyCont');
const media = !box ? '' : box.querySelector('video, iframe, embed, object') ? '[동영상]' : box.querySelector('img') ? '[이미지]' : '';
return {
  title: title ? title.getAttribute('title') || '' : '', head: t('.writerProfile .countGroup'),
  body: t('.bodyCont') || media, nick: nick ? nick.textContent.trim() : '',
  total: t('.commentlistbox .comm2').replace(/[^\d]/g, ''), comments: comments,
};
"""


def make_driver(headful: bool) -> webdriver.Chrome:
    """크롬 드라이버를 만든다."""
    opts = webdriver.ChromeOptions()
    if not headful:
        opts.add_argument("--headless=new")
    opts.page_load_strategy = "eager"
    opts.add_argument("--window-size=1366,2000")
    opts.add_argument("--lang=ko-KR")
    driver = webdriver.Chrome(options=opts)
    driver.set_page_load_timeout(40)
    return driver


def nap() -> None:
    """요청 사이에 1~2초 쉰다."""
    time.sleep(random.uniform(DELAY["min_delay_sec"], DELAY["max_delay_sec"]))


def open_search(driver: webdriver.Chrome, query: str, page: int) -> list[dict]:
    """커뮤니티 통합검색을 최신순으로 열고 해당 쪽의 글 목록을 돌려준다."""
    driver.get(BASE + "/")
    nap()
    driver.execute_script(
        "const f=[...document.querySelectorAll('form')].find(f=>(f.getAttribute('action')||'').includes('/search'));"
        "f.elements['keyword'].value=arguments[0]; f.submit()", query)
    time.sleep(3)
    driver.execute_script("document.search_form.sort.value='DATE'; s_go('community','ALL',arguments[0])", page)
    time.sleep(3)
    return driver.execute_script(LIST_JS)


class Browser:
    """다시 띄울 수 있는 드라이버와 연속 실패 횟수를 함께 들고 있다."""

    def __init__(self, headful: bool):
        self.headful, self.fails = headful, 0
        self.driver = make_driver(headful)

    def restart(self) -> None:
        """드라이버를 새로 띄운다."""
        self.quit()
        self.driver = make_driver(self.headful)

    def quit(self) -> None:
        """드라이버를 닫는다. 이미 죽은 드라이버여도 넘어간다."""
        try:
            self.driver.quit()
        except Exception:  # noqa: BLE001
            pass

    def ok(self) -> None:
        """성공하면 연속 실패 횟수를 지운다."""
        self.fails = 0

    def fail(self, company: str, what: str, err: Exception) -> None:
        """실패를 기록한다. 연속 실패가 상한에 닿으면 중단하고, 아니면 잠시 쉬었다가 드라이버를 다시 띄운다."""
        log_failure(company, what, err)
        self.fails += 1
        if self.fails >= MAX_FAILS:
            raise SystemExit(f"실패가 {self.fails}번 연속이라 중단합니다. 차단 여부를 확인하고, 막혔으면 팀과 운영자에게 알리세요.")
        time.sleep(10 * self.fails)
        self.restart()


def search(browser: Browser, company: str, query: str, lo: date, hi: date, prog: dict, save) -> bool:
    """검색 결과를 최신순으로 내려가며 기간 안의 글을 prog["items"]에 모은다.

    한 쪽을 읽을 때마다 저장한다. 기간보다 오래된 글까지 내려갔거나 결과가 끝나면 True,
    끝까지 확인하지 못하면 False를 돌려주고 다음 실행에서 이어서 돈다.
    """
    saved = prog["pages"].get(query, 0)
    # 이어 돌 때는 두 쪽 앞에서 시작한다. 그 사이 글이 지워지면 뒤의 글이 앞쪽으로 당겨지기 때문이다.
    page, opened, empty, previous = max(saved - 1, 1), False, 0, None
    while page <= MAX_PAGES:
        try:
            if opened:
                nap()
                browser.driver.execute_script("s_go('community','ALL',arguments[0])", page)
                time.sleep(2)
                rows = browser.driver.execute_script(LIST_JS)
            else:
                rows = open_search(browser.driver, query, page)
                opened = True
        except WebDriverException as e:
            browser.fail(company, f"{query} {page}쪽", e)
            opened = False
            continue
        days = []
        for r in rows:
            m = re.fullmatch(r"(\d{2})\. (\d{2})\. (\d{2})", r["date"])
            if m:
                days.append((date(2000 + int(m[1]), int(m[2]), int(m[3])), r))
        if not days:
            empty += 1
            if empty >= PAGE_TRIES:
                log_failure(company, f"{query} {page}쪽", ValueError("검색 결과가 비어 있어 미완료"))
                return False
            time.sleep(5 * empty)
            browser.restart()
            opened = False
            continue
        empty = 0
        browser.ok()
        hrefs = [r["href"] for _, r in days]
        if hrefs == previous:  # 마지막 쪽을 넘기면 같은 목록이 다시 나온다
            return True
        previous = hrefs
        for day, r in days:
            if lo <= day <= hi:
                prog["items"].setdefault(r["href"], {**r, "query": query})
        prog["pages"][query] = page
        save()
        if min(day for day, _ in days) < lo:
            return True
        if page % 50 == 0:
            browser.restart()
            opened = False
        page += 1
    log_failure(company, query, ValueError(f"{MAX_PAGES}쪽 안에 {lo}까지 닿지 못해 미완료"))
    return False


def mentions(text: str, company: str) -> bool:
    """글에 기업명이나 별칭이 있는지 대소문자 없이 본다. 영문 이름은 SKT, KTX처럼 다른 낱말의 일부면 세지 않는다."""
    c = CONFIG["companies"][company]
    for name in [c["name_ko"], *c.get("aliases", [])]:
        pattern = re.escape(name)
        if name.isascii():
            pattern = f"(?<![A-Za-z]){pattern}(?![A-Za-z])"
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def relevant(title: str, body: str, company: str) -> bool:
    """기업명과 사고 관련어가 있고 제외어가 없으면 통과."""
    c = CONFIG["companies"][company]
    text = f"{title} {body}"
    if any(x in title for x in c["exclude"]):
        return False
    return mentions(text, company) and bool(RELEVANT.search(text))


# 댓글은 100개 단위로 쪽이 나뉘고 처음에는 마지막 쪽이 보인다. 현재 쪽 번호(없으면 1)를 읽는다.
PAGER_JS = r"""
const a = document.querySelector('a[href^="javascript:sel_cmt_paging"]');
const cur = a && a.parentElement.querySelector('strong');
return cur ? parseInt(cur.textContent, 10) : 1;
"""


def read_post(driver: webdriver.Chrome) -> dict:
    """열려 있는 글 화면을 읽는다. 댓글이 여러 쪽이면 앞쪽을 차례로 열어 등록순으로 합친다."""
    page = driver.execute_script(POST_JS)
    last = driver.execute_script(PAGER_JS)
    if last <= 1:
        return page
    merged: dict[str, dict] = {}
    for n in range(1, last):
        nap()
        driver.execute_script("sel_cmt_paging(arguments[0])", str(n))
        for _ in range(20):
            time.sleep(0.5)
            if driver.execute_script(PAGER_JS) == n:
                break
        else:
            raise ValueError(f"댓글 {n}쪽을 열지 못함")
        for c in driver.execute_script(POST_JS)["comments"]:
            merged.setdefault(c["id"], c)
    for c in page["comments"]:
        merged.setdefault(c["id"], c)
    page["comments"] = list(merged.values())
    return page


def to_rows(page: dict, item: dict, company: str, query: str) -> list[dict]:
    """화면에서 읽은 글과 댓글을 공통 칼럼 행으로 바꾼다."""
    code, no = re.search(r"code=(\w+)&No=(\d+)", item["href"]).groups()
    url = f"{BASE}/view?code={code}&No={no}"
    pid = f"{PLATFORM}_{code}_{no}"
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    m = re.search(r"(\d{4}\.\d{2}\.\d{2}).*?(\d{2}:\d{2})", page["head"])
    created, precision = to_kst(f"{m[1]} {m[2]}")
    likes = re.search(r"추천\s*([\d,]+)", page["head"])
    base = {"platform": PLATFORM, "company": company, "query": query, "url": url, "src_title": page["title"],
            "src_press": item["board"], "src_published_at": created, "src_comment_total": page["total"],
            "collected_at": now}
    rows = [{**base, "doc_id": pid, "doc_type": "post", "parent_id": "", "title": page["title"],
             "text": " ".join(page["body"].split()), "created_at": created, "date_precision": precision,
             "likes": likes[1].replace(",", "") if likes else "", "dislikes": "", "n_replies": page["total"],
             "author_hash": author_hash(page["nick"])}]
    lo, hi = collect_range(company)
    top = ""
    for c in page["comments"]:
        doc_id = f"{pid}_c{c['id']}"
        if not c["reply"]:
            top = doc_id
        text = " ".join(c["text"].split())
        if not text or text.startswith("삭제된 댓글"):
            continue
        at, prec = to_kst("20" + c["date"].strip())
        if not (lo.isoformat() <= at[:10] <= hi.isoformat()):
            continue
        rows.append({**base, "doc_id": doc_id, "doc_type": "reply" if c["reply"] else "comment",
                     "parent_id": (top or pid) if c["reply"] else pid, "title": "", "text": text,
                     "created_at": at, "date_precision": prec, "likes": c["likes"].replace(",", ""),
                     "dislikes": c["dislikes"].replace(",", ""), "n_replies": "",
                     "author_hash": author_hash(c["nick"])})
    for r in rows[1:]:
        if r["doc_type"] == "comment":
            r["n_replies"] = str(sum(x["parent_id"] == r["doc_id"] for x in rows))
    return rows


def log_failure(company: str, what: str, err: Exception) -> None:
    """실패한 검색어나 글을 기록한다."""
    with open(PROGRESS / f"bobae_{company}_failures.tsv", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M}\t{what}\t{type(err).__name__}: {str(err)[:200]}\n")


def run(company: str, lo: date, hi: date, headful: bool) -> None:
    """검색어별로 글 목록을 만든 뒤 글을 하나씩 열어 저장한다."""
    PROGRESS.mkdir(parents=True, exist_ok=True)
    path = PROGRESS / f"bobae_{company}_{lo}_{hi}.json"
    prog = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"searched": [], "items": {}, "done": []}
    save = lambda: path.write_text(json.dumps(prog, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    prog.setdefault("pages", {})
    prog.setdefault("failed", [])
    browser = Browser(headful)
    incomplete = []
    try:
        for q in queries(company):
            if q in prog["searched"]:
                continue
            t0 = time.time()
            if search(browser, company, q, lo, hi, prog, save):
                prog["searched"].append(q)
                save()
                state = "완료"
            else:
                incomplete.append(q)
                state = "미완료"
            print(f"검색 {q!r} {state}: {prog['pages'].get(q, 0)}쪽까지, 누적 {len(prog['items'])}건, {time.time() - t0:.0f}초", flush=True)
        # 전에 실패한 글은 뒤로 보낸다. 지워진 글 몇 개 때문에 매번 앞에서 멈추지 않게 한다.
        done, failed = set(prog["done"]), set(prog["failed"])
        todo = sorted((h for h in prog["items"] if h not in done), key=lambda h: h in failed)
        t0, kept, skipped, short = time.time(), 0, 0, 0
        for i, href in enumerate(todo, 1):
            item = prog["items"][href]
            try:
                nap()
                browser.driver.get(BASE + href)
                time.sleep(2)
                page = read_post(browser.driver)
                if not page["title"]:
                    raise ValueError("글 화면을 읽지 못함 (삭제되었거나 구조가 다름)")
                if relevant(page["title"], page["body"], company):
                    save_raw(to_rows(page, item, company, item["query"]), PLATFORM, company)
                    kept += 1
                    if int(page["total"] or 0) > len(page["comments"]):
                        short += 1
                        log_failure(company, href, ValueError(f"댓글 {page['total']}개 중 {len(page['comments'])}개만 읽음"))
                else:
                    skipped += 1
                browser.ok()
                prog["done"].append(href)
                save()
            except (WebDriverException, ValueError, TypeError) as e:
                if href not in prog["failed"]:
                    prog["failed"].append(href)
                    save()
                browser.fail(company, href, e)
            if i % 20 == 0:
                print(f"글 {i}/{len(todo)}: 저장 {kept}, 무관 {skipped}, 댓글 누락 {short}, 글당 {(time.time() - t0) / i:.1f}초", flush=True)
            if i % 50 == 0:
                browser.restart()
        print(f"끝: 글 {len(todo)}개 중 저장 {kept}, 무관 {skipped}, 실패 {len(todo) - kept - skipped}, "
              f"댓글 누락 {short}, 글당 {(time.time() - t0) / max(len(todo), 1):.1f}초", flush=True)
        if incomplete:
            raise SystemExit(f"미완료 검색어: {', '.join(incomplete)}. 같은 명령으로 다시 실행하세요.")
    finally:
        browser.quit()


def main() -> None:
    """명령행 인자를 읽어 수집을 시작한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", required=True, choices=list(CONFIG["companies"]))
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--pilot", action="store_true", help="D0 ~ D+7만")
    ap.add_argument("--headful", action="store_true")
    a = ap.parse_args()
    lo, hi = collect_range(a.company)
    if a.pilot:
        lo, hi = d0(a.company), d0(a.company) + timedelta(days=7)
    lo = date.fromisoformat(a.start) if a.start else lo
    hi = date.fromisoformat(a.end) if a.end else hi
    run(a.company, lo, hi, a.headful)


if __name__ == "__main__":
    main()
