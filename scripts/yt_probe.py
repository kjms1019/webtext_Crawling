"""YouTube Data API 키의 호출당 사용량을 확인하는 파일럿.

videos.list, search.list, commentThreads.list를 한 번씩만 부른다. 각 호출 전에 멈추므로
Google Cloud 콘솔에서 사용량을 확인한 뒤 Enter를 누른다.
키는 .env의 YOUTUBE_API_KEY에서 읽고, 요청 헤더로만 보내며 화면과 로그에 남기지 않는다.

사용법:
    python scripts/yt_probe.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "yt_probe.log"
API = "https://www.googleapis.com/youtube/v3/"
PLACEHOLDER = "여기에_키_붙여넣기"
KST = timezone(timedelta(hours=9))
SEARCH_QUERY = "쿠팡 개인정보 유출"


def load_key() -> str:
    """.env에서 키를 읽는다. 없거나 자리표시자면 안내만 하고 끝낸다."""
    key = (dotenv_values(ROOT / ".env").get("YOUTUBE_API_KEY") or "").strip()
    if not key or key == PLACEHOLDER:
        sys.exit("에러: .env의 YOUTUBE_API_KEY가 비어 있거나 자리표시자 그대로입니다.")
    return key


def log(kind: str) -> None:
    """호출 시각(KST)과 호출 종류만 로그에 덧붙인다."""
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} KST\t{kind}\n")


def call(key: str, kind: str, resource: str, params: dict) -> str:
    """API를 한 번 부르고 결과를 요약해 출력한다. 에러 이유를 돌려주고, 성공이면 빈 문자열이다."""
    log(kind)
    try:
        # 키를 주소에 넣으면 예외 메시지에 섞일 수 있어 헤더로 보낸다.
        res = requests.get(API + resource, params=params, headers={"X-goog-api-key": key}, timeout=30)
    except requests.RequestException as e:
        print(f"요청 실패: {type(e).__name__}")
        return "requestFailed"
    try:
        data = res.json()
    except ValueError:
        data = {}
    print(f"HTTP 상태코드: {res.status_code}")
    if not res.ok:
        errors = data.get("error", {}).get("errors") or [{}]
        reason = errors[0].get("reason", "알 수 없음")
        print(f"에러 이유: {reason}")
        return reason
    print(f"반환 항목 수: {len(data.get('items', []))}")
    print(f"nextPageToken: {'있음' if data.get('nextPageToken') else '없음'}")
    return ""


def main() -> None:
    """영상 ID를 입력받아 세 가지 호출을 순서대로 한 번씩 실행한다."""
    key = load_key()
    video_id = input("영상 ID를 입력하세요: ").strip()
    if not video_id:
        sys.exit("에러: 영상 ID가 비어 있습니다.")
    steps = [
        ("videos.list", "videos", {"part": "snippet,statistics", "id": video_id}),
        ("search.list", "search", {"q": SEARCH_QUERY, "type": "video", "part": "snippet", "maxResults": 50,
                                   "regionCode": "KR", "relevanceLanguage": "ko", "order": "relevance"}),
        ("commentThreads.list", "commentThreads", {"videoId": video_id, "part": "snippet", "maxResults": 100,
                                                   "order": "time", "textFormat": "plainText"}),
    ]
    searches = others = 0
    for i, (kind, resource, params) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {kind}")
        input("콘솔 사용량 확인 후 Enter")
        reason = call(key, kind, resource, params)
        if kind == "search.list":
            searches += 1
        else:
            others += 1
        if reason == "quotaExceeded":
            print("할당량을 넘어 중단합니다.")
            break
    print(f"\n총 호출 횟수: 검색 {searches}회, 그 외 {others}회")


if __name__ == "__main__":
    main()
