"""R1과 R2 코딩의 일치도를 묶음 수준 Krippendorff's α로 계산한다 (docs/04_codebook.md "절차").

사용법:
    python scripts/response_agreement.py                          # 모든 이벤트
    python scripts/response_agreement.py --exclude KT-E03 ...     # 연습 코딩 이벤트 제외

- 묶음(부인, 축소, 재건, 보강)과 corrective, instructing을 문장마다 표시 여부(0/1)로 보고 명목 α를 낸다.
- 두 코더가 모두 코딩한 문장만 쓴다. 0.80 이상 확정, 0.67 이상 잠정 수용.
- 엇갈린 문장 목록을 events/response_disagreements.csv로 저장한다.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402

UNITS = {
    "deny": ["attack_accuser", "denial", "scapegoat"],
    "diminish": ["excuse", "justification"],
    "rebuild": ["compensation", "apology"],
    "bolster": ["reminder", "ingratiation", "victimage"],
    "corrective": ["corrective"],
    "instructing": ["instructing"],
}
CODES = [c for cols in UNITS.values() for c in cols]


def alpha_nominal(a: list, b: list) -> float:
    """두 코더, 결측 없는 명목 자료의 Krippendorff's α."""
    pairs = Counter()
    for x, y in zip(a, b):
        pairs[(x, y)] += 1
        pairs[(y, x)] += 1
    n_c = Counter()
    for (x, _), k in pairs.items():
        n_c[x] += k
    n = sum(n_c.values())
    d_o = sum(k for (x, y), k in pairs.items() if x != y) / n
    d_e = sum(n_c[x] * n_c[y] for x in n_c for y in n_c if x != y) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1 - d_o / d_e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[], help="연습 코딩 이벤트")
    args = ap.parse_args()

    enc = CONFIG["encoding"]
    s = pd.read_csv(DATA / "events" / "response_sentences.csv", dtype=str, encoding=enc, keep_default_na=False)
    s = s[~s.event_id.isin(args.exclude)]
    r1 = s[s.coder == "R1"].set_index(["event_id", "sent_no"])
    r2 = s[s.coder == "R2"].set_index(["event_id", "sent_no"])
    keys = r1.index.intersection(r2.index)
    coded = lambda df: df.loc[keys, CODES].ne("").any(axis=1)  # noqa: E731
    keys = keys[coded(r1).values & coded(r2).values]
    r1, r2 = r1.loc[keys], r2.loc[keys]
    v1 = r1[CODES].replace("", "0").astype(int)
    v2 = r2[CODES].replace("", "0").astype(int)

    rows = []
    for unit, cols in UNITS.items():
        a, b = v1[cols].max(axis=1).tolist(), v2[cols].max(axis=1).tolist()
        al = alpha_nominal(a, b)
        verdict = "확정" if al >= 0.80 else "잠정 수용" if al >= 0.67 else "기준 수정 후 재코딩"
        rows.append(dict(unit=unit, n=len(a), r1_marked=sum(a), r2_marked=sum(b),
                         disagree=sum(x != y for x, y in zip(a, b)), alpha=round(al, 4), verdict=verdict))
    res = pd.DataFrame(rows)
    print(f"비교 문장 {len(keys)}개 (제외 이벤트: {', '.join(args.exclude) or '없음'})")
    print(res.to_string(index=False))

    diff = (v1 != v2).any(axis=1)
    show = lambda v: v.apply(lambda r: " ".join(c for c in CODES if r[c]) or "-", axis=1)  # noqa: E731
    dis = pd.DataFrame({"sentence": r1.loc[diff, "sentence"], "R1": show(v1[diff]), "R2": show(v2[diff])}).reset_index()
    out = DATA / "events" / "response_disagreements.csv"
    dis.to_csv(out, index=False, encoding=enc)
    print(f"\n엇갈린 문장 {len(dis)}개 -> {out.name}")


if __name__ == "__main__":
    main()
