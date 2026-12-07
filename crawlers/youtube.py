"""C3 YouTube 수집기. YouTube Data API v3만 사용한다 (Selenium 없음).

1) search: 기간 창마다 관련도순으로 영상을 검색해 logs/yt_cache/에 저장한다.
2) videos: 영상 정보를 조회하고, 제목에 기업명이 없거나 제외어가 있는 영상을 뺀다.
3) comments: 남은 영상의 댓글과 답글을 받아 raw/YOUTUBE/{COMPANY}_YOUTUBE.csv에 저장한다.

사용 예 (전체 기간은 config quota.YOUTUBE.full_companies에 있는 기업만):
    python crawlers/youtube.py --company COUPANG --phase all      # D-21 ~ D+180
    python crawlers/youtube.py --company COUPANG --pilot          # D0 ~ D+7
검색은 한 쪽이 가득 차면(50건) 다음 쪽을 받고 창마다 최대 3쪽까지다.

키는 .env의 YOUTUBE_API_KEY에서 읽어 요청 헤더로만 보낸다. 데이터는 환경변수 WEBTEXT_DATA_ROOT가
없으면 저장소의 data/에 저장한다. 다시 실행하면 받은 검색 결과와 끝낸 영상은 건너뛴다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
ENV = dotenv_values(ROOT / ".env")
if ENV.get("TEAM_SALT"):
    os.environ.setdefault("TEAM_SALT", ENV["TEAM_SALT"])
sys.path.insert(0, str(ROOT))
from common.schema import CONFIG, DATA, author_hash, collect_range, d0, save_raw, to_kst  # noqa: E402

PLATFORM = "YOUTUBE"
QUOTA = CONFIG["quota"][PLATFORM]
API = "https://www.googleapis.com/youtube/v3/"
KST = ZoneInfo(CONFIG["timezone"])
PACIFIC = ZoneInfo("America/Los_Angeles")
UTC = ZoneInfo("UTC")
LOGS = ROOT / "logs"
CACHE = LOGS / "yt_cache"
STATE = LOGS / "yt_state.json"
FAILED = LOGS / "yt_failed.csv"
MENTION = re.compile(r"@[^\s,:]+")


class ApiError(Exception):
    """API가 돌려준 에러. reason은 error.errors[0].reason이다."""

    def __init__(self, status: int, reason: str):
        super().__init__(f"HTTP {status} {reason}")
        self.status, self.reason = status, reason


class Stop(Exception):
    """할당량 때문에 이번 실행을 끝낸다."""


def read_json(path: Path, default):
    """JSON 파일이 있으면 읽고 없으면 기본값을 돌려준다."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path: Path, data) -> None:
    """도중에 꺼져도 깨지지 않게 임시 파일에 쓰고 바꿔 넣는다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for i in range(10):  # 윈도우에서 백신, 동기화가 잠시 파일을 잡으면 바꿔 넣기가 거부된다
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(1)


def quota_day() -> str:
    """할당량 기준 날짜(태평양시)를 돌려준다."""
    return datetime.now(PACIFIC).date().isoformat()


def next_reset() -> str:
    """다음 태평양시 자정을 KST 문자열로 돌려준다."""
    tomorrow = datetime.now(PACIFIC).date() + timedelta(days=1)
    midnight = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=PACIFIC)
    return f"{midnight.astimezone(KST):%Y-%m-%d %H:%M} KST"


class Client:
    """호출 횟수를 할당량 일별로 기록하면서 API를 부른다."""

    def __init__(self, key: str):
        self.key = key
        self.session = requests.Session()
        self.searches_this_run = 0

    def count(self, resource: str) -> None:
        """호출 한 번을 오늘 할당량 일에 더해 바로 저장한다."""
        state = read_json(STATE, {})
        today = state.setdefault(quota_day(), {"search": 0, "other": 0})
        today["search" if resource == "search" else "other"] += 1
        write_json(STATE, state)
        self.searches_this_run += resource == "search"

    def get(self, resource: str, params: dict) -> dict:
        """API를 부른다. 429는 5초 쉬고 최대 3번 다시 시도한다."""
        for attempt in range(4):
            used = read_json(STATE, {}).get(quota_day(), {})
            if resource == "search" and used.get("search", 0) >= QUOTA["search_calls_per_day_stop"]:
                raise Stop(f"오늘 검색 호출이 {used['search']}회라 멈춥니다.")
            self.count(resource)
            try:
                res = self.session.get(API + resource, params=params, headers={"X-goog-api-key": self.key}, timeout=30)
            except requests.RequestException as e:
                raise ApiError(0, type(e).__name__) from None
            try:
                data = res.json()
            except ValueError:
                data = {}
            if res.ok:
                return data
            reason = (data.get("error", {}).get("errors") or [{}])[0].get("reason", "unknown")
            if res.status_code == 403 and reason == "quotaExceeded":
                raise Stop("403 quotaExceeded: 할당량을 넘었습니다.")
            if res.status_code == 429 and attempt < 3:
                time.sleep(5)
                continue
            raise ApiError(res.status_code, reason)
        raise ApiError(429, "rateLimitExceeded")


def log_failed(company: str, stage: str, target: str, reason: str) -> None:
    """실패하거나 건너뛴 대상을 logs/yt_failed.csv에 남긴다."""
    FAILED.parent.mkdir(parents=True, exist_ok=True)
    new = not FAILED.exists()
    with open(FAILED, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_kst", "company", "stage", "target", "reason"])
        w.writerow([f"{datetime.now(KST):%Y-%m-%d %H:%M}", company, stage, target, reason])


def windows(company: str, pilot: bool) -> list[tuple[int, int]]:
    """config의 (시작일, 끝일, 간격)을 D0 기준 (첫날, 마지막날) 창 목록으로 편다."""
    out = []
    for lo, hi, step in QUOTA["windows"]:
        for start in range(lo, hi + 1, step):
            out.append((start, min(start + step - 1, hi)))
    if pilot:
        first, last = QUOTA["pilot_days"]
        out = [(a, b) for a, b in out if a >= first and b <= last]
    return out


def rfc3339(day: date) -> str:
    """KST 그날 0시를 UTC RFC3339 문자열로 바꾼다."""
    return datetime(day.year, day.month, day.day, tzinfo=KST).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def kst_time(published_at: str) -> str:
    """API의 UTC publishedAt을 KST "YYYY-MM-DD HH:MM"으로 바꾼다.

    to_kst()는 시간대를 바꾸지 않으므로 먼저 KST로 옮긴 뒤 넘긴다.
    """
    t = datetime.fromisoformat(published_at.replace("Z", "+00:00")).astimezone(KST)
    return to_kst(t.strftime("%Y-%m-%d %H:%M"))[0]


def search_phase(client: Client, company: str, pilot: bool) -> None:
    """(기업, 검색어, 창, 페이지)마다 한 번씩 검색해 캐시에 저장한다."""
    name = CONFIG["companies"][company]["name_ko"]
    for term in QUOTA["query_terms"]:
        query = f"{name} {term}"
        for a, b in windows(company, pilot):
            token = None
            for page in range(1, QUOTA["max_pages"] + 1):
                path = cache_path(company, query, a, b, page)
                data = read_json(path, None)
                if data is None:
                    params = {"q": query, "type": "video", "part": "snippet", "maxResults": QUOTA["max_results"],
                              "order": "relevance", "regionCode": "KR", "relevanceLanguage": "ko",
                              "publishedAfter": rfc3339(d0(company) + timedelta(days=a)),
                              "publishedBefore": rfc3339(d0(company) + timedelta(days=b + 1))}
                    if token:
                        params["pageToken"] = token
                    try:
                        res = client.get("search", params)
                    except ApiError as e:
                        log_failed(company, "search", f"{query} D{a:+d}~D{b:+d} p{page}", e.reason)
                        break
                    data = {"query": query, "videoIds": [i["id"]["videoId"] for i in res.get("items", [])],
                            "nextPageToken": res.get("nextPageToken", "")}
                    write_json(path, data)
                    print(f"검색 {query!r} D{a:+d}~D{b:+d} {page}쪽: {len(data['videoIds'])}건", flush=True)
                token = data["nextPageToken"]
                if len(data["videoIds"]) < QUOTA["max_results"] or not token:
                    break


def cache_path(company: str, query: str, a: int, b: int, page: int) -> Path:
    """검색 결과 캐시 파일 경로를 만든다."""
    return CACHE / f"{company}_{query.replace(' ', '-')}_D{a:+d}_{b:+d}_p{page}.json"


def found_videos(company: str, pilot: bool) -> dict[str, str]:
    """캐시에서 {영상 ID: 처음 찾은 검색어}를 모은다."""
    name = CONFIG["companies"][company]["name_ko"]
    out: dict[str, str] = {}
    for term in QUOTA["query_terms"]:
        for a, b in windows(company, pilot):
            for page in range(1, QUOTA["max_pages"] + 1):
                data = read_json(cache_path(company, f"{name} {term}", a, b, page), None)
                for vid in (data or {}).get("videoIds", []):
                    out.setdefault(vid, data["query"])
    return out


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


def exclude_reason(info: dict, company: str) -> str:
    """영상을 뺄 이유를 돌려준다. 빈 문자열이면 댓글을 받는다."""
    c = CONFIG["companies"][company]
    title = info["title"].lower()
    if not mentions(title, company):
        return "제목에 기업명 없음"
    for word in c["exclude"]:
        if word.lower() in title:
            return f"제외어: {word}"
    lo, hi = collect_range(company)
    if not lo.isoformat() <= info["published"][:10] <= hi.isoformat():
        return "게시일이 수집 기간 밖"
    return ""


def videos_phase(client: Client, company: str, pilot: bool) -> dict[str, dict]:
    """영상 정보를 50개씩 조회해 저장하고, 필터를 통과한 영상만 돌려준다."""
    found = found_videos(company, pilot)
    path = CACHE / f"videos_{company}.json"
    infos = read_json(path, {})
    missing = [v for v in found if v not in infos]
    for i in range(0, len(missing), 50):
        batch = missing[i:i + 50]
        res = client.get("videos", {"part": "snippet,statistics", "id": ",".join(batch)})
        for item in res.get("items", []):
            s, st = item["snippet"], item.get("statistics", {})
            infos[item["id"]] = {
                "title": s.get("title", ""), "description": s.get("description", ""),
                "channel": s.get("channelTitle", ""), "published": kst_time(s["publishedAt"]),
                "author_hash": author_hash(s.get("channelId")),
                "likes": st.get("likeCount", ""), "comments": st.get("commentCount", ""),
            }
        for vid in set(batch) - set(infos):
            log_failed(company, "videos", vid, "조회 결과 없음")
        write_json(path, infos)
    kept, excluded = {}, []
    for vid, query in found.items():
        if vid not in infos:
            continue
        reason = exclude_reason(infos[vid], company)
        if reason:
            excluded.append((vid, reason))
        else:
            kept[vid] = {**infos[vid], "query": query}
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"yt_excluded_{company}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "reason"])
        w.writerows(excluded)
    print(f"영상: 검색 {len(found)}개, 대상 {len(kept)}개, 제외 {len(excluded)}개 {dict(Counter(r for _, r in excluded))}", flush=True)
    return kept


def base_row(company: str, vid: str, info: dict) -> dict:
    """영상 행과 댓글 행에 공통인 칼럼을 만든다."""
    return {"platform": PLATFORM, "company": company, "query": info["query"],
            "url": f"https://www.youtube.com/watch?v={vid}", "date_precision": "minute", "src_title": info["title"],
            "src_press": info["channel"], "src_published_at": info["published"],
            "src_comment_total": info["comments"], "dislikes": "",
            "collected_at": datetime.now(KST).strftime("%Y-%m-%d %H:%M")}


def video_row(company: str, vid: str, info: dict) -> dict:
    """영상을 post 행으로 바꾼다."""
    return {**base_row(company, vid, info), "doc_id": f"{PLATFORM}_{vid}", "doc_type": "post", "parent_id": "",
            "title": info["title"], "text": " ".join(info["description"].split()), "created_at": info["published"],
            "likes": info["likes"], "n_replies": "", "author_hash": info["author_hash"]}


def comment_row(company: str, vid: str, info: dict, comment: dict, parent: str, n_replies) -> dict:
    """댓글이나 답글 하나를 행으로 바꾼다. 표시 이름은 읽지 않고, 본문의 @멘션은 가린다."""
    s = comment["snippet"]
    author = (s.get("authorChannelId") or {}).get("value", "")
    text = MENTION.sub("@(사용자)", " ".join(s.get("textDisplay", "").split()))
    return {**base_row(company, vid, info), "doc_id": f"{PLATFORM}_{vid}_c{comment['id']}",
            "doc_type": "reply" if parent != f"{PLATFORM}_{vid}" else "comment", "parent_id": parent,
            "title": "", "text": text, "created_at": kst_time(s["publishedAt"]), "likes": s.get("likeCount", 0),
            "n_replies": n_replies, "author_hash": author_hash(author)}


def collect_comments(client: Client, company: str, vid: str, info: dict, rows: list[dict]) -> int:
    """영상 하나의 댓글과 답글을 rows에 담는다. 답글 추가 호출 횟수를 돌려준다."""
    video_id = f"{PLATFORM}_{vid}"
    token, tops, calls = None, 0, 0
    while tops < QUOTA["max_top_comments_per_video"]:
        params = {"part": "snippet,replies", "videoId": vid, "maxResults": 100, "order": "time", "textFormat": "plainText"}
        if token:
            params["pageToken"] = token
        res = client.get("commentThreads", params)
        for thread in res.get("items", [])[:QUOTA["max_top_comments_per_video"] - tops]:
            tops += 1
            top = thread["snippet"]["topLevelComment"]
            total = thread["snippet"].get("totalReplyCount", 0)
            rows.append(comment_row(company, vid, info, top, video_id, total))
            parent = rows[-1]["doc_id"]
            replies = {r["id"]: r for r in thread.get("replies", {}).get("comments", [])}
            reply_token = None
            if total > len(replies):
                while calls < QUOTA["max_reply_calls_per_video"]:
                    p = {"part": "snippet", "parentId": top["id"], "maxResults": 100, "textFormat": "plainText"}
                    if reply_token:
                        p["pageToken"] = reply_token
                    calls += 1
                    try:
                        more = client.get("comments", p)
                    except ApiError as e:
                        log_failed(company, "replies", f"{vid} {top['id']}", e.reason)
                        break
                    replies.update({r["id"]: r for r in more.get("items", [])})
                    reply_token = more.get("nextPageToken")
                    if not reply_token:
                        break
            rows += [comment_row(company, vid, info, r, parent, "") for r in replies.values()]
        token = res.get("nextPageToken")
        if not token:
            break
    return calls


def comments_phase(client: Client, company: str, videos: dict[str, dict], progress: dict) -> None:
    """영상마다 댓글을 받아 저장한다. 끝낸 영상은 다시 받지 않는다."""
    lo, hi = collect_range(company)
    path = CACHE / f"progress_{company}.json"
    for i, (vid, info) in enumerate(videos.items(), 1):
        if vid in progress["done"]:
            continue
        rows: list[dict] = []
        error, calls = "", 0

        def flush() -> int:
            """수집 기간 밖 댓글을 빼고 저장한다. 버린 수를 돌려준다."""
            inside = [r for r in rows if lo.isoformat() <= r["created_at"][:10] <= hi.isoformat()]
            save_raw([video_row(company, vid, info)] + inside, PLATFORM, company)
            return len(rows) - len(inside)

        try:
            calls = collect_comments(client, company, vid, info, rows)
        except Stop:
            flush()  # 받은 데까지 저장한다. 끝낸 영상으로 표시하지 않아 다음에 다시 받는다.
            raise
        except ApiError as e:
            error = e.reason
            log_failed(company, "comments", vid, error)
        dropped = flush()
        # 댓글이 막혔거나 영상이 사라진 경우는 다시 시도해도 같으므로 끝낸 것으로 본다.
        if not error or error in ("commentsDisabled", "videoNotFound"):
            progress["done"][vid] = {"dropped": dropped}
            write_json(path, progress)
        print(f"영상 {i}/{len(videos)} {vid}: 댓글 {len(rows) - dropped:,}건 저장, 기간 밖 {dropped}건, "
              f"답글 추가 호출 {calls}회 {error}", flush=True)


def write_readme(company: str, searches: int) -> None:
    """수집 결과 요약을 raw/YOUTUBE/README.md에 쓴다."""
    import pandas as pd

    folder = DATA / "raw" / PLATFORM
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["# YOUTUBE 원자료 (C3)", "", "| 기업 | 영상 | 댓글 | 답글 | 누적 검색 호출 |", "|---|---|---|---|---|"]
    for c in CONFIG["companies"]:
        f = folder / f"{c}_{PLATFORM}.csv"
        if not f.exists():
            continue
        kinds = pd.read_csv(f, dtype=str, encoding=CONFIG["encoding"], keep_default_na=False)["doc_type"].value_counts()
        used = read_json(CACHE / f"progress_{c}.json", {}).get("searches", 0)
        lines.append(f"| {c} | {kinds.get('post', 0)} | {kinds.get('comment', 0)} | {kinds.get('reply', 0)} | {used} |")
    dropped = sum(v["dropped"] for v in read_json(CACHE / f"progress_{company}.json", {}).get("done", {}).values())
    lines += ["", f"- 실행 시각: {datetime.now(KST):%Y-%m-%d %H:%M} KST ({company}, 이번 실행 검색 호출 {searches}회)",
              f"- 수집 기간 밖이라 버린 댓글 ({company}): {dropped}건", "- 코드: crawlers/youtube.py", "", "## 실패 목록", ""]
    if FAILED.exists():
        with open(FAILED, encoding="utf-8-sig", newline="") as f:
            lines += [f"- {r['company']} {r['stage']} {r['target']}: {r['reason']}" for r in csv.DictReader(f)]
    else:
        lines.append("없음")
    (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """명령행 인자를 읽어 단계별로 실행한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", required=True, choices=list(CONFIG["companies"]))
    ap.add_argument("--phase", default="all", choices=["search", "videos", "comments", "all"])
    ap.add_argument("--pilot", action="store_true", help="D0 ~ D+7만")
    a = ap.parse_args()
    if a.company not in QUOTA["full_companies"]:
        sys.exit(f"아직 열지 않은 기업입니다. 지금은 {', '.join(QUOTA['full_companies'])}만 됩니다.")
    key = (ENV.get("YOUTUBE_API_KEY") or "").strip()
    if not key or key == "여기에_키_붙여넣기":
        sys.exit("에러: .env의 YOUTUBE_API_KEY가 비어 있거나 자리표시자 그대로입니다.")
    if not os.environ.get("TEAM_SALT"):
        sys.exit("에러: .env의 TEAM_SALT가 없습니다.")

    client = Client(key)
    path = CACHE / f"progress_{a.company}.json"
    progress = read_json(path, {"done": {}, "searches": 0})
    code = 0
    try:
        if a.phase in ("search", "all"):
            search_phase(client, a.company, a.pilot)
        if a.phase != "search":
            videos = videos_phase(client, a.company, a.pilot)
            if a.phase in ("comments", "all"):
                comments_phase(client, a.company, videos, progress)
    except Stop as e:
        print(f"{e}\n다음 리셋: {next_reset()}")
        code = 1
    except ApiError as e:
        log_failed(a.company, a.phase, "-", e.reason)
        print(f"API 에러로 중단합니다: {e}")
        code = 1
    finally:
        progress["searches"] += client.searches_this_run
        write_json(path, progress)
        write_readme(a.company, client.searches_this_run)
        used = read_json(STATE, {}).get(quota_day(), {"search": 0, "other": 0})
        print(f"오늘 할당량 일({quota_day()}, 태평양시) 호출: 검색 {used['search']}회, 그 외 {used['other']}회")
    sys.exit(code)


if __name__ == "__main__":
    main()
