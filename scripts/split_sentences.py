"""response_events.csv의 full_text를 kss로 문장 분리해 response_sentences.csv 틀을 만든다.

사용법:
    python scripts/split_sentences.py              # full_text가 있는 이벤트만 분리
    python scripts/split_sentences.py --coder R2   # coder 칼럼 값 (기본 R1)

이미 response_sentences.csv에 있는 (event_id, coder) 조합은 건드리지 않고 새 이벤트만 덧붙인다.
그래서 코딩을 시작한 뒤에 다시 돌려도 코딩 값이 지워지지 않는다.
코딩 칼럼은 비워 두고, 사람이 docs/04_codebook.md 기준으로 채운다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402

CODE_COLUMNS = [
    "attack_accuser", "denial", "scapegoat",
    "excuse", "justification",
    "compensation", "apology",
    "reminder", "ingratiation", "victimage",
    "corrective", "instructing",
    "comp_type", "comp_amount",
]
SENT_COLUMNS = ["event_id", "sent_no", "sentence", "coder"] + CODE_COLUMNS


def split(text: str) -> list[str]:
    """본문을 줄 단위로 나눈 뒤 각 줄을 kss로 문장 분리한다."""
    import kss

    out: list[str] = []
    for line in str(text).splitlines():
        line = line.strip()
        if line:
            out.extend(s.strip() for s in kss.split_sentences(line) if s.strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", default="R1", choices=["R1", "R2", "final"])
    args = ap.parse_args()

    enc = CONFIG["encoding"]
    ev_path = DATA / "events" / "response_events.csv"
    out_path = DATA / "events" / "response_sentences.csv"
    events = pd.read_csv(ev_path, dtype=str, encoding=enc, keep_default_na=False)

    old = (pd.read_csv(out_path, dtype=str, encoding=enc, keep_default_na=False)
           if out_path.exists() else pd.DataFrame(columns=SENT_COLUMNS))
    done = set(zip(old["event_id"], old["coder"]))

    rows, skipped = [], []
    for ev in events.itertuples():
        if (ev.event_id, args.coder) in done:
            continue
        if not ev.full_text.strip():
            skipped.append(ev.event_id)
            continue
        for i, s in enumerate(split(ev.full_text), 1):
            rows.append({"event_id": ev.event_id, "sent_no": i, "sentence": s, "coder": args.coder})

    new = pd.DataFrame(rows).reindex(columns=SENT_COLUMNS).astype(object).fillna("")
    pd.concat([old, new], ignore_index=True).to_csv(out_path, index=False, encoding=enc)
    print(f"{len(new)}문장 추가 -> {out_path}")
    if skipped:
        print(f"full_text가 비어 건너뛴 이벤트 {len(skipped)}개: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
