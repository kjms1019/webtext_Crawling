"""세 사람의 라벨링 엑셀을 모아 일치도(Krippendorff α)를 내고 labels/gold.csv를 만든다. 규칙은 docs/11_labeling_guide.md.

- 입력: DATA/labels/done/라벨링_{이름}.xlsx (드라이브 labels/done/에 올린 파일), DATA/labels/label_key.csv
- 일치도: 공통 60건으로 칸마다 명목 척도 α를 낸다. 감정은 그 사람이 부정이라고 한 문항만 쓴다.
  세 사람 몫 모두 AI가 라벨링했다. 같은 시스템(LABELER)의 라벨은 공통 문항에서 한 표로 묶고,
  서로 다른 시스템 사이의 α(예: Claude 대 가은 AI)를 낸다.
- gold.csv: 혼자 한 문항은 그 사람 값, 공통 문항은 다수결(3명 중 2명). 셋이 다 다르면 final을 비우고 disagreements.csv에 남긴다.
  시스템이 둘뿐이라 둘이 다르면 final이 빈칸이 된다. disagreements.csv에서 준모가 final 값을 정해 적으면 다음 실행 때 반영된다.

    python scripts/label_agreement.py
"""
from __future__ import annotations

import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402
from scripts.make_label_sets import CODERS, LABEL_COLS, LABELER  # noqa: E402

LAB = DATA / "labels"
FIELDS = [c for c, allowed in LABEL_COLS if allowed]
ISSUES = [c for c, allowed in LABEL_COLS if allowed == ["1"]]
ALLOWED = {c: set(a) for c, a in LABEL_COLS if a}


def load_coder(name: str) -> pd.DataFrame | None:
    """한 사람의 엑셀을 읽어 규칙에 맞게 정리한다. 파일이 없으면 None."""
    path = LAB / "done" / f"라벨링_{name}.xlsx"
    if not path.exists():
        return None
    df = pd.read_excel(path, sheet_name="라벨링", dtype=str).fillna("")
    df = df[["문항", *FIELDS, "메모"]].rename(columns={"문항": "item_id"})
    for c in FIELDS:
        df[c] = df[c].str.strip()
    done = df["관련"] != ""
    rel = df["관련"] == "관련"
    for c in ISSUES:  # 관련인 문항에서 비운 쟁점은 0이다
        df.loc[rel, c] = df.loc[rel, c].replace("", "0")
    df.loc[~rel, [c for c in FIELDS if c != "관련"]] = ""
    df.loc[df["감성"] != "부정", "감정"] = ""
    bad = [(r["item_id"], c, r[c]) for _, r in df.iterrows() for c in FIELDS
           if r[c] not in ALLOWED[c] | {"", "0"}]
    missing = df[rel & ((df["감성"] == "") | ((df["감성"] == "부정") & (df["감정"] == "")))]["item_id"].tolist()
    print(f"{name}: {done.sum()} / {len(df)}건 완료" + (f", 허용 밖 값 {bad[:5]}" if bad else "")
          + (f", 감성이나 감정 빈칸 {missing[:10]}" if missing else ""))
    df["coder"] = name
    return df[done]


def alpha_nominal(units: list[list[str]]) -> float | None:
    """명목 척도 Krippendorff α. units는 문항마다 코더들의 값 목록(빈 값 제외)."""
    units = [u for u in units if len(u) >= 2]
    coincide: Counter[tuple[str, str]] = Counter()
    for u in units:
        for a, b in permutations(range(len(u)), 2):
            coincide[(u[a], u[b])] += 1 / (len(u) - 1)
    n = sum(coincide.values())
    if n <= 1:
        return None
    marg: Counter[str] = Counter()
    for (a, _), v in coincide.items():
        marg[a] += v
    d_o = sum(v for (a, b), v in coincide.items() if a != b) / n
    d_e = sum(marg[a] * marg[b] for a in marg for b in marg if a != b) / (n * (n - 1))
    return None if d_e == 0 else 1 - d_o / d_e


def majority(vals: list[str]) -> str:
    """3명 중 2명 이상 같은 값이면 그 값, 아니면 빈칸."""
    vals = [v for v in vals if v != ""]
    if not vals:
        return ""
    v, n = Counter(vals).most_common(1)[0]
    return v if n >= 2 or len(vals) == 1 else ""


def main() -> None:
    """일치도를 출력하고 gold.csv, disagreements.csv를 만든다."""
    key = pd.read_csv(LAB / "label_key.csv", dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    frames = [f for f in (load_coder(c) for c in CODERS) if f is not None]
    if not frames:
        print(f"{LAB / 'done'}에 라벨링 파일이 없습니다.")
        return
    long = pd.concat(frames, ignore_index=True)
    shared = long[long["item_id"].isin(key.loc[key["assign"] == "공통", "item_id"])]

    print("\n공통 문항 일치도 (Krippendorff α, 0.80 이상 확정, 0.67 이상 잠정 수용)")
    systems = shared.assign(system=shared["coder"].map(LABELER)).drop_duplicates(["item_id", "system"])
    print(f"  라벨러 시스템: {', '.join(sorted(systems['system'].unique()))}")
    for c in FIELDS:
        units = systems.groupby("item_id")[c].apply(lambda s: [v for v in s if v != ""]).tolist()
        a = alpha_nominal(units)
        n = sum(len(u) >= 2 for u in units)
        print(f"  {c:<10} α = {'-' if a is None else f'{a:.2f}'}  (문항 {n})")

    rows, disagree = [], []
    old = LAB / "disagreements.csv"
    fixed = (pd.read_csv(old, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
             .set_index(["item_id", "field"])["final"] if old.exists() and old.stat().st_size > 10 else pd.Series(dtype=str))
    long = long.assign(system=long["coder"].map(LABELER))
    for item, g in long.groupby("item_id"):
        votes = g.drop_duplicates("system")  # 같은 시스템은 한 표
        row = {"item_id": item, "source": votes["system"].iloc[0] if len(votes) == 1 else "다수결"}
        for coder, r in g.set_index("coder").iterrows():
            for c in FIELDS:
                row[f"{c}_{coder}"] = r[c]
        for c in FIELDS:
            vals = votes[c].tolist()
            final = majority(vals)
            if len(votes) > 1 and len(set(vals)) > 1:
                manual = fixed.get((item, c), "")
                final = manual or final
                disagree.append({"item_id": item, "field": c, **dict(zip(votes["system"], vals)), "final": final})
            row[c] = final
        # 최종값도 규칙을 지킨다: 관련 없음이면 나머지 비움, 감성이 부정이 아니면 감정 비움
        if row["관련"] != "관련":
            row.update({c: "" for c in FIELDS if c != "관련"})
        elif row["감성"] != "부정":
            row["감정"] = ""
        rows.append(row)
    gold = key.merge(pd.DataFrame(rows), on="item_id", how="left")
    gold.to_csv(LAB / "gold.csv", index=False, encoding=CONFIG["encoding"])
    pd.DataFrame(disagree, columns=["item_id", "field", *sorted(set(LABELER.values())), "final"]).to_csv(
        old, index=False, encoding=CONFIG["encoding"])
    open_items = sum(d["final"] == "" for d in disagree)
    print(f"\n저장: {LAB / 'gold.csv'} ({gold['관련'].fillna('').ne('').sum()} / {len(gold)}건 라벨 있음), "
          f"{old} (불일치 {len(disagree)}칸, 그중 다수결이 안 돼 준모가 정해야 할 칸 {open_items})")


if __name__ == "__main__":
    main()
