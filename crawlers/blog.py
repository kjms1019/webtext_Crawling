"""C2 네이버 블로그 글 수집기 (Selenium).

기업, 날짜마다 네이버 블로그 검색의 기간을 그날 하루로 걸어 관련도순으로 검색하고,
검색 결과의 제목에 기업명이 있고 제목+요약에 사고 관련어(quota.BLOG.prefilter_regex)가 있는 글만 골라
검색어별로 번갈아 섞어 하루 최대 quota.BLOG.max_posts_per_day 개 글의 본문을 읽는다.
검색어는 기업명 + quota.BLOG.query_terms, 기업명 + extra_query 이다.
본문은 iframe(mainFrame) 안에 있으므로 전환해서 읽는다.
공개 페이지를 브라우저로 렌더링해 읽기만 하고 내부 API를 직접 호출하지 않는다.
블로그 이름과 닉네임은 저장하지 않고 블로그 ID를 author_hash()로 바꾼 값만 남긴다.
광고, 체험단 글도 거르지 않고 그대로 저장한다(정제는 나중에 한 번에).

사용 예:
    python crawlers/blog.py --company COUPANG --pilot             # D0 ~ D+7 파일럿
    python crawlers/blog.py --company COUPANG                     # 전체 기간 (D-21 ~ D+180)
    python crawlers/blog.py --company KT --start 2025-09-01 --end 2025-09-30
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
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, author_hash, collect_range, d0, save_raw, to_kst  # noqa: E402

PLATFORM = "BLOG"
QUOTA = CONFIG["quota"][PLATFORM]
DELAY = CONFIG["politeness"]
PREFILTER = re.compile(QUOTA["prefilter_regex"])
AD_TITLE = re.compile(QUOTA["ad_title_regex"], re.IGNORECASE)
POST_RE = re.compile(r"^https?://(?:m\.)?blog\.naver\.com/([A-Za-z0-9_\-]+)/(\d{6,})(?:[/?#]|$)")
SEARCH_URL = ("https://search.naver.com/search.naver?ssc=tab.blog.all&sm=tab_opt&query={q}"
              "&nso=so:r,p:from{d}to{d}")
PROGRESS = DATA / "progress"
SAVE_EVERY = 10          # 이 개수마다 CSV와 진행 상황을 저장한다
RESTART_EVERY = 100      # 이 개수마다 브라우저를 새로 띄운다
MAX_SCROLLS = 6          # 검색어 하나에서 결과를 더 불러오려고 내리는 최대 횟수
BACKOFF_SEC = [300, 900, 1800]  # 차단이 의심되면 이만큼 쉬고 다시 시도한다. 다 써도 안 되면 종료 코드 3
MAX_POST_TRIES = 2       # 글 하나를 여는 최대 시도 횟수 (넘으면 포기하고 실패 목록에 남는다)
FAIL_STREAK = 5          # 글 열기가 이만큼 연달아 실패하면 차단으로 보고 쉰다
EXIT_BLOCKED = 3
# 네이버가 자동 접근을 막을 때 보이는 문구
BLOCK_RE = re.compile(r"자동입력 방지|비정상적인 (?:접근|검색)|일시적으로 (?:제한|차단)|보안 확인|captcha", re.IGNORECASE)


class Blocked(Exception):
    """네이버가 접근을 막은 것으로 보일 때."""

# 검색 결과의 링크와 그 글자. 같은 글을 가리키는 링크(제목, 요약)의 글자를 모으면 제목+요약이 된다.
LINKS_JS = "return [...document.querySelectorAll('a')].map(a => [a.href, a.innerText.replace('새 창 열림', '')])"

# mainFrame 안에서 읽는다. 스마트에디터 ONE(se-), 2.0(se_), 구형(#postViewArea)을 차례로 본다.
POST_JS = r"""
const q = s => document.querySelector(s);
const t = s => { const e = q(s); return e ? e.innerText : ''; };
const body = t('.se-main-container') || t('.se_component_wrap') || t('#postViewArea');
const cc = q('#commentCount');
return {
  title: t('.se-title-text') || t('.se_title') || t('.pcol1') || t('.htitle'),
  date: t('.se_publishDate') || t('.date') || t('._postAddDate'),
  body: body,
  likes: (q('.u_likeit_text._count') || {}).textContent || '',
  comments: cc ? (cc.textContent.trim() || '0') : '',
};
"""


def make_driver(headful: bool) -> webdriver.Chrome:
    """크롬 드라이버를 만든다."""
    opts = webdriver.ChromeOptions()
    if not headful:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1366,2000")
    opts.add_argument("--lang=ko-KR")
    opts.add_argument("--blink-settings=imagesEnabled=false")  # 본문 글자만 읽으므로 이미지는 받지 않는다
    opts.page_load_strategy = "eager"  # 필요한 요소는 아래에서 직접 기다린다
    return webdriver.Chrome(options=opts)


def queries(company: str) -> list[str]:
    """블로그용 검색어: 기업명 + quota.BLOG.query_terms, 기업명 + extra_query."""
    c = CONFIG["companies"][company]
    return [f'{c["name_ko"]} {t}' for t in QUOTA["query_terms"]] + [f'{c["name_ko"]} {c["extra_query"]}']


def looks_relevant(title: str, text: str, company: str) -> bool:
    """검색 결과의 제목에 기업명이 있고, 제목+요약에 사고 관련어가 있고, 제외어가 없으면 통과.
    기업명을 요약에서도 찾으면 '쿠팡 파트너스 활동의 일환' 같은 광고 고지문 때문에 거의 다 통과한다.
    제목에 사고 관련어가 없는데 광고 패턴(ad_title_regex, 예: KT텔레캅 CCTV 설치)이 있으면 뺀다."""
    c = CONFIG["companies"][company]
    if any(x.lower() in title.lower() for x in c["exclude"]):
        return False
    if not name_re(company).search(title) or not PREFILTER.search(text):
        return False
    return bool(PREFILTER.search(title)) or not AD_TITLE.search(title)


def name_re(company: str) -> re.Pattern:
    """제목에서 기업명을 찾는 정규식. 영문 이름은 앞뒤에 영문자가 붙으면 다른 이름으로 본다(KT ≠ SKT)."""
    name = CONFIG["companies"][company]["name_ko"]
    return re.compile(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", re.IGNORECASE)


def nap() -> None:
    """요청 사이에 1~2초 쉰다."""
    time.sleep(random.uniform(DELAY["min_delay_sec"], DELAY["max_delay_sec"]))


def check_blocked(driver: webdriver.Chrome) -> None:
    """화면에 차단 문구가 보이면 Blocked를 던진다. 정상 페이지가 아닐 때(검색 결과 0개, 글 iframe 없음)만 부른다."""
    head = driver.execute_script("return (document.body ? document.body.innerText : '').slice(0, 3000)") or ""
    if BLOCK_RE.search(head):
        raise Blocked(head[:120].replace("\n", " "))


def search_posts(driver: webdriver.Chrome, query: str, day: date, company: str,
                 want: int) -> tuple[list[tuple[str, str]], int]:
    """그날 하루로 기간을 건 블로그 검색 결과에서 제목+요약이 관련 있어 보이는 (블로그ID, 글번호)를
    관련도 순서대로 돌려준다. 결과 전체 개수도 같이 돌려준다.
    더 내려도 통과하는 글이 늘지 않으면 그 검색어는 멈춘다."""
    def collect() -> tuple[list[tuple[str, str]], int]:
        # 글마다 첫 번째로 글자가 있는 링크가 제목, 나머지가 요약이다.
        title: dict[tuple[str, str], str] = {}
        text: dict[tuple[str, str], str] = {}
        for h, t in driver.execute_script(LINKS_JS):
            m = POST_RE.match(h or "")
            if m:
                k, t = m.groups(), " ".join((t or "").split())
                text[k] = text.get(k, "") + " " + t
                if not title.get(k) and t:
                    title[k] = t
        return [k for k in text if looks_relevant(title.get(k, ""), text[k], company)], len(text)

    driver.get(SEARCH_URL.format(q=urllib.parse.quote(query), d=day.strftime("%Y%m%d")))
    WebDriverWait(driver, 10).until(lambda d: d.execute_script("return document.readyState") != "loading")
    time.sleep(1.5)
    out, n_all = collect()
    if n_all == 0:  # 결과가 있으면 차단이 아니다. 결과 요약에 '일시적으로 차단' 같은 말이 흔히 나온다
        check_blocked(driver)
    for _ in range(MAX_SCROLLS):
        if len(out) >= want:
            break
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
        nap()
        more, n_more = collect()
        if n_more <= n_all:
            time.sleep(1.5)  # 늦게 붙는 결과를 한 번 더 기다린다
            more, n_more = collect()
        if n_more <= n_all or len(more) <= len(out):
            out, n_all = more, n_more
            break  # 결과가 끝났거나, 새로 붙은 결과에 관련 글이 하나도 없다
        out, n_all = more, n_more
    return out, n_all


def candidates(driver: webdriver.Chrome, company: str, day: date,
               want: int) -> tuple[list[tuple[tuple[str, str], str]], int]:
    """검색어별 결과를 번갈아 섞어 (글, 처음 찾은 검색어) 후보 목록을 만든다. 관련도 상위가 앞에 온다.
    거르기 전 검색 결과 수 합계도 같이 돌려준다."""
    lists, n_all = [], 0
    for q in queries(company):
        found, n = search_posts(driver, q, day, company, want)
        lists.append((q, found))
        n_all += n
        nap()
    out, seen = [], set()
    for i in range(max((len(v) for _, v in lists), default=0)):
        for q, v in lists:
            if i < len(v) and v[i] not in seen:
                seen.add(v[i])
                out.append((v[i], q))
    return out, n_all


def read_post(driver: webdriver.Chrome, blog_id: str, log_no: str) -> dict:
    """글을 열고 mainFrame으로 전환해 제목, 작성 시각, 본문, 공감 수, 댓글 수를 읽는다."""
    driver.get(f"https://blog.naver.com/{blog_id}/{log_no}")
    try:
        try:
            WebDriverWait(driver, 10).until(EC.frame_to_be_available_and_switch_to_it((By.ID, "mainFrame")))
        except TimeoutException:
            check_blocked(driver)
            raise
        WebDriverWait(driver, 10).until(lambda d: d.execute_script(
            "return !!document.querySelector('.se-main-container, .se_component_wrap, #postViewArea')"))
        try:  # 공감 수는 늦게 붙는다
            WebDriverWait(driver, 3).until(lambda d: d.execute_script(
                "const e = document.querySelector('.u_likeit_text._count'); return e && e.textContent.trim() !== ''"))
        except TimeoutException:
            pass
        return driver.execute_script(POST_JS)
    finally:
        driver.switch_to.default_content()


def to_row(meta: dict, company: str, query: str, blog_id: str, log_no: str, now: str) -> dict:
    """글에서 읽은 내용을 공통 칼럼 행으로 바꾼다."""
    created, precision = to_kst(" ".join(meta["date"].split()))
    return {
        "doc_id": f"{PLATFORM}_{blog_id}_{log_no}", "platform": PLATFORM, "company": company, "query": query,
        "doc_type": "post", "parent_id": "", "url": f"https://blog.naver.com/{blog_id}/{log_no}",
        "title": " ".join(meta["title"].split()), "text": " ".join(meta["body"].replace("​", " ").split()),
        "created_at": created, "date_precision": precision,
        "likes": meta["likes"].replace(",", "").strip(), "dislikes": "",
        "n_replies": meta["comments"].replace(",", "").strip(),
        "author_hash": author_hash(blog_id),
        "src_title": "", "src_press": "", "src_published_at": "", "src_comment_total": "",
        "collected_at": now,
    }


def load_progress(company: str) -> dict:
    """진행 상황을 불러온다.
    done_days 끝낸 날짜, posts 다시 열지 않을 글, partial 하다 만 날짜에 저장한 글,
    failed 아직 못 연 글 {글: {day, query, tries, err}}, day_stats 날짜별 검색 결과 수와 저장 수."""
    p = PROGRESS / f"blog_{company}.json"
    prog = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"done_days": [], "posts": [], "partial": {}, "failed": {}, "day_stats": {}, **prog}


def save_progress(company: str, prog: dict) -> None:
    """진행 상황을 저장한다."""
    PROGRESS.mkdir(parents=True, exist_ok=True)
    (PROGRESS / f"blog_{company}.json").write_text(json.dumps(prog, ensure_ascii=False), encoding="utf-8")


def log_failure(company: str, day: date, what: str, err: Exception) -> None:
    """실패한 날짜나 글을 기록한다."""
    PROGRESS.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS / f"blog_{company}_failures.tsv", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M}\t{day}\t{what}\t{type(err).__name__}: {str(err)[:200]}\n")


class Collector:
    """브라우저 하나로 한 기업을 수집한다. 차단이 의심되면 쉬었다가 같은 일을 다시 한다."""

    def __init__(self, company: str, headful: bool) -> None:
        self.company, self.headful = company, headful
        self.lo, self.hi = collect_range(company)
        self.prog = load_progress(company)
        self.seen = set(self.prog["posts"])
        self.driver = make_driver(headful)
        self.n_opened = 0
        self.rows: list[dict] = []

    def restart(self) -> None:
        """브라우저를 새로 띄운다."""
        try:
            self.driver.quit()
        except WebDriverException:
            pass
        self.driver = make_driver(self.headful)

    def flush(self) -> None:
        """모은 행과 진행 상황을 저장한다."""
        if self.rows:
            save_raw(self.rows, PLATFORM, self.company)
            self.rows.clear()
        self.prog["posts"] = sorted(self.seen)
        save_progress(self.company, self.prog)

    def patiently(self, what: str, fn):
        """fn()을 실행하다 Blocked가 나면 BACKOFF_SEC만큼 쉬고 다시 한다. 다 써도 막히면 종료 코드 3."""
        for wait in [*BACKOFF_SEC, None]:
            try:
                return fn()
            except Blocked as e:
                self.flush()
                if wait is None:
                    print(f"[차단] {what}: 쉬어도 풀리지 않아 멈춥니다. 나중에 같은 명령으로 이어서 도세요. ({e})", flush=True)
                    self.driver.quit()
                    sys.exit(EXIT_BLOCKED)
                print(f"[차단 의심] {what}: {wait // 60}분 쉬고 다시 시도합니다. ({e})", flush=True)
                self.driver.quit()
                time.sleep(wait)
                self.driver = make_driver(self.headful)

    def cool_down(self, why: str) -> None:
        """차단이 의심될 때 첫 단계만큼 쉬고 브라우저를 새로 띄운다."""
        self.flush()
        print(f"[차단 의심] {why}: {BACKOFF_SEC[0] // 60}분 쉽니다.", flush=True)
        self.driver.quit()
        time.sleep(BACKOFF_SEC[0])
        self.driver = make_driver(self.headful)

    def open_post(self, key: str, day: str, query: str, now: str) -> bool:
        """글 하나를 열어 저장 목록에 넣는다. 성공하면 True. 실패는 failed에 남겨 나중에 다시 시도한다."""
        blog_id, log_no = key.split("/")
        try:
            meta = read_post(self.driver, blog_id, log_no)
            row = to_row(meta, self.company, query, blog_id, log_no, now)
        except Blocked:
            raise
        except (WebDriverException, ValueError) as e:
            f = self.prog["failed"].setdefault(key, {"day": day, "query": query, "tries": 0})
            f["tries"] += 1
            f["err"] = f"{type(e).__name__}: {str(e)[:120]}"
            if f["tries"] >= MAX_POST_TRIES:
                self.seen.add(key)  # 더는 열지 않는다. failed에는 남겨 보고서에 나온다
            log_failure(self.company, date.fromisoformat(day), key, e)
            if isinstance(e, WebDriverException) and not isinstance(e, TimeoutException):
                self.restart()
            return False
        finally:
            self.n_opened += 1
            nap()
            if self.n_opened % RESTART_EVERY == 0:
                self.restart()
        self.seen.add(key)
        self.prog["failed"].pop(key, None)
        if self.lo.isoformat() <= row["created_at"][:10] <= self.hi.isoformat():
            self.rows.append(row)
            self.prog["partial"].setdefault(day, []).append(key)
        if len(self.rows) >= SAVE_EVERY:
            self.flush()
        return True

    def search_day(self, day: date, quota: int) -> tuple[list, int]:
        """그날 후보를 찾는다. 검색 결과가 0개면 차단을 의심해 한 번 더 확인한다."""
        cands, n = self.patiently(f"{day} 검색", lambda: candidates(self.driver, self.company, day, quota))
        if n == 0:
            time.sleep(60)
            cands, n = self.patiently(f"{day} 검색", lambda: candidates(self.driver, self.company, day, quota))
            if n == 0:
                log_failure(self.company, day, "zero_results", Exception("6개 검색어 모두 결과 0개"))
        return cands, n

    def day(self, day: date) -> None:
        """하루치를 수집한다."""
        key_day, quota = day.isoformat(), QUOTA["max_posts_per_day"]
        t0 = time.time()
        for attempt in range(3):  # 네트워크 오류(ERR_CONNECTION_CLOSED 등)는 잠시 뒤 다시 하면 대개 풀린다
            try:
                cands, n_results = self.search_day(day, quota)
                break
            except WebDriverException as e:
                log_failure(self.company, day, f"search (시도 {attempt + 1})", e)
                self.restart()
                time.sleep(30 * (attempt + 1))
        else:
            return  # done_days에 넣지 않는다. run()이 끝에 한 번 더 시도한다
        t_search = time.time() - t0
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        picked = self.prog["partial"].setdefault(key_day, [])
        n_fail, streak, secs = 0, 0, []
        for (blog_id, log_no), q in cands:
            if len(picked) >= quota:
                break
            key = f"{blog_id}/{log_no}"
            if key in self.seen:
                continue
            t1 = time.time()
            ok = self.patiently(f"{day} 글 {key}", lambda: self.open_post(key, key_day, q, now))
            if ok:
                streak = 0
                secs.append(time.time() - t1)
            else:
                n_fail, streak = n_fail + 1, streak + 1
                if streak >= FAIL_STREAK:  # 글이 줄줄이 안 열리면 차단으로 보고 쉰다
                    streak = 0
                    self.cool_down(f"{day} 글 {FAIL_STREAK}개 연속 실패")
            picked = self.prog["partial"][key_day]
        self.prog["day_stats"][key_day] = {
            "results": n_results, "candidates": len(cands), "saved": len(picked), "failed": n_fail,
            "capped": len(picked) >= quota, "seconds": round(time.time() - t0),
        }
        self.prog["done_days"].append(key_day)
        self.prog["partial"].pop(key_day, None)
        self.flush()
        avg = sum(secs) / len(secs) if secs else 0
        d_n = (day - d0(self.company)).days
        print(f"{self.company} {day} (D{d_n:+d}) 검색결과 {n_results}, 후보 {len(cands)}, 글 {len(picked)}/{quota}, "
              f"실패 {n_fail}, 검색 {t_search:.0f}초, 글당 {avg:.1f}초(대기 제외), 합계 {time.time() - t0:.0f}초", flush=True)

    def retry_failed(self) -> None:
        """failed에 남은 글을 한 번 더 열어 본다."""
        todo = [(k, v) for k, v in self.prog["failed"].items() if v["tries"] < MAX_POST_TRIES]
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        ok = sum(bool(self.patiently(f"재시도 {k}", lambda k=k, v=v: self.open_post(k, v["day"], v["query"], now)))
                 for k, v in todo)
        self.flush()
        print(f"{self.company} 실패 글 재시도 {len(todo)}건 중 {ok}건 성공, 남은 실패 {len(self.prog['failed'])}건", flush=True)


def run(company: str, days: list[date], headful: bool, retry: bool = True) -> None:
    """날짜 목록을 돌며 글을 골라 본문을 저장하고, 끝나면 실패한 글을 한 번 더 시도한다."""
    c = Collector(company, headful)
    try:
        for day in days:
            if day.isoformat() not in c.prog["done_days"]:
                c.day(day)
        missed = [d for d in days if d.isoformat() not in c.prog["done_days"]]
        if missed:  # 검색 오류로 건너뛴 날을 한 번 더 시도한다
            print(f"{company} 건너뛴 날 {len(missed)}일 다시 시도: {[d.isoformat() for d in missed]}", flush=True)
            time.sleep(60)
            for day in missed:
                c.day(day)
            left = [d.isoformat() for d in days if d.isoformat() not in c.prog["done_days"]]
            if left:
                print(f"{company} 끝내 못 한 날 {len(left)}일: {left}. 같은 명령으로 다시 돌리면 이 날만 한다", flush=True)
        if retry:
            c.retry_failed()
    finally:
        c.flush()
        try:
            c.driver.quit()
        except WebDriverException:
            pass


def main() -> None:
    """명령행 인자를 읽어 수집을 시작한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", required=True, choices=list(CONFIG["companies"]))
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--pilot", action="store_true", help="D0 ~ D+7만")
    ap.add_argument("--retry-failures", action="store_true", help="날짜는 돌지 않고 실패한 글만 다시 시도")
    ap.add_argument("--headful", action="store_true")
    a = ap.parse_args()

    if a.retry_failures:
        run(a.company, [], a.headful)
        return
    lo, hi = collect_range(a.company)
    if a.pilot:
        lo, hi = d0(a.company), d0(a.company) + timedelta(days=7)
    lo = date.fromisoformat(a.start) if a.start else lo
    hi = date.fromisoformat(a.end) if a.end else hi
    days = [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]
    run(a.company, days, a.headful)


if __name__ == "__main__":
    main()
