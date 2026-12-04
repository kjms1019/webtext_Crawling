"""블로그 본 수집을 무인으로 돌리는 감독 스크립트.

- .env를 읽어 TEAM_SALT, WEBTEXT_DATA_ROOT를 넣고 crawlers/blog.py를 기업별로 차례로 돌린다.
- 수집기가 죽으면 2분 뒤, 차단으로 멈추면(종료 코드 3) 60분 뒤 같은 명령으로 이어서 돌린다.
- 기업 하나가 끝날 때마다 validate_raw.py와 blog_qa.py를 돌려 결과를 로그에 남긴다.
- 도는 동안 윈도우가 절전에 들어가지 않게 한다.
- 같은 와이파이에서 C1(뉴스)과 동시에 돌리지 않는다 (docs/02_crawling_spec.md).

사용법:
    python scripts/run_blog.py                                  # 쿠팡, KT, 롯데카드 전체 기간
    python scripts/run_blog.py --companies KT LOTTECARD --pilot
    python scripts/run_blog.py --local                          # 드라이브 대신 저장소의 data/ 에 저장
로그: WEBTEXT_DATA_ROOT/progress/run_blog.log
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_ATTEMPTS = 12
WAIT_CRASH, WAIT_BLOCKED = 120, 3600


def load_env(local: bool) -> dict:
    """.env를 읽어 환경 변수를 만든다. 드라이브 경로가 없으면 멈춘다."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                if v.strip():
                    env[k.strip()] = v.strip()
    if not env.get("TEAM_SALT"):
        sys.exit(".env에 TEAM_SALT가 없습니다.")
    if local:
        env.pop("WEBTEXT_DATA_ROOT", None)
    elif not env.get("WEBTEXT_DATA_ROOT") or not Path(env["WEBTEXT_DATA_ROOT"]).is_dir():
        sys.exit(f"WEBTEXT_DATA_ROOT 폴더가 없습니다: {env.get('WEBTEXT_DATA_ROOT')!r}\n"
                 "드라이브 공유 폴더를 연결하거나 --local 로 저장소의 data/ 에 저장하세요.")
    return env


def keep_awake() -> None:
    """윈도우가 절전에 들어가지 않게 한다 (프로세스가 끝나면 자동으로 풀린다)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main() -> None:
    """기업별로 수집기를 돌리고 죽거나 막히면 다시 돌린다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", nargs="+", default=["COUPANG", "KT", "LOTTECARD"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()

    env = load_env(a.local)
    data = Path(env.get("WEBTEXT_DATA_ROOT") or ROOT / "data")
    log_path = data / "progress" / "run_blog.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    keep_awake()

    def log(msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def run(args: list[str]) -> int:
        """하위 프로세스를 돌리며 출력을 화면과 로그에 같이 남긴다."""
        p = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            log("  " + line.rstrip())
        return p.wait()

    log(f"시작: {a.companies} {'파일럿' if a.pilot else '전체 기간'}, 저장 위치 {data}")
    for company in a.companies:
        cmd = ["crawlers/blog.py", "--company", company] + (["--pilot"] if a.pilot else [])
        for attempt in range(1, MAX_ATTEMPTS + 1):
            log(f"{company} 수집 시도 {attempt}")
            rc = run(cmd)
            if rc == 0:
                break
            wait = WAIT_BLOCKED if rc == 3 else WAIT_CRASH
            log(f"{company} 종료 코드 {rc} ({'차단' if rc == 3 else '오류'}). {wait // 60}분 뒤 이어서 돌립니다.")
            time.sleep(wait)
        else:
            log(f"{company} {MAX_ATTEMPTS}번 시도해도 끝나지 않아 다음 기업으로 넘어갑니다.")
        raw = data / "raw" / "BLOG" / f"{company}_BLOG.csv"
        if raw.exists():
            log(f"{company} 형식 검사 종료 코드 {run(['scripts/validate_raw.py', str(raw)])}")
        log(f"{company} 품질 점검 종료 코드 {run(['scripts/blog_qa.py', '--company', company])}")
    # 마지막으로 기업마다 한 번 더 돌린다. 끝낸 날은 건너뛰므로, 오류로 빠진 날과 못 연 글만 채운다
    for company in a.companies:
        log(f"{company} 빠진 날 확인")
        run(["crawlers/blog.py", "--company", company] + (["--pilot"] if a.pilot else []))
    log("끝")


if __name__ == "__main__":
    main()
