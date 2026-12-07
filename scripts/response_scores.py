"""response_sentences.csv의 코딩으로 대응 발표 점수를 계산한다 (docs/04_codebook.md "점수 계산").

사용법:
    python scripts/response_scores.py              # coder=final 값으로 계산
    python scripts/response_scores.py --coder R2   # 특정 코더 값으로 계산 (합의 전 확인용)

결과:
    events/response_scores_{coder}.csv   이벤트 1행: 문장 수, 묶음별 문장 수, 이벤트 점수 S_e(c), 재발 방지 점수
    events/response_company_{coder}.csv  기업 1행: 이벤트 점수 평균, 재발 방지 평균, 일관성 C

- 전략 문장: 부인, 축소, 재건, 보강 중 하나라도 표시된 문장 (corrective, instructing만 있으면 제외)
- S_e(c) = 묶음 c가 표시된 문장 수 / 전략 문장 수. 전략 문장이 없는 이벤트는 NA이고 기업 평균에서 빠진다.
- 재발 방지 점수 = corrective 문장 수 / 그 이벤트 전체 문장 수
- 일관성 C = 1 - H / ln 3, p_k = 기업 점수(k) / (부인 + 축소 + 재건). 주 전략이 없으면 NA.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402

GROUPS = {
    "deny": ["attack_accuser", "denial", "scapegoat"],
    "diminish": ["excuse", "justification"],
    "rebuild": ["compensation", "apology"],
    "bolster": ["reminder", "ingratiation", "victimage"],
}
MAIN = ["deny", "diminish", "rebuild"]


def consistency(row: pd.Series) -> float:
    """주 전략 세 묶음의 기업 점수로 일관성 C를 계산한다."""
    total = sum(row[k] for k in MAIN)
    if not total or math.isnan(total):
        return float("nan")
    h = -sum((row[k] / total) * math.log(row[k] / total) for k in MAIN if row[k] > 0)
    return 1 - h / math.log(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", default="final", choices=["R1", "R2", "final"])
    args = ap.parse_args()

    enc = CONFIG["encoding"]
    events = pd.read_csv(DATA / "events" / "response_events.csv", dtype=str, encoding=enc, keep_default_na=False)
    sents = pd.read_csv(DATA / "events" / "response_sentences.csv", dtype=str, encoding=enc, keep_default_na=False)
    sents = sents[sents.coder == args.coder].copy()
    if sents.empty:
        sys.exit(f"coder={args.coder} 문장이 없습니다. --coder 를 확인하세요.")
    codes = [c for cols in GROUPS.values() for c in cols] + ["corrective", "instructing"]
    blank = (sents[codes] == "").all(axis=1)
    if blank.any():
        print(f"[주의] 코딩 칸이 빈 문장 {blank.sum()}개는 0으로 봅니다: {sorted(sents[blank].event_id.unique())}")
    sents[codes] = sents[codes].replace("", "0").astype(int)

    for g, cols in GROUPS.items():
        sents[g] = sents[cols].max(axis=1)
    sents["strategy"] = sents[list(GROUPS)].max(axis=1)

    ev = sents.groupby("event_id").agg(
        n_sent=("sentence", "size"), n_strategy=("strategy", "sum"),
        **{f"n_{g}": (g, "sum") for g in GROUPS},
        n_corrective=("corrective", "sum"), n_instructing=("instructing", "sum"),
    ).reset_index()
    for g in GROUPS:
        ev[g] = (ev[f"n_{g}"] / ev.n_strategy).where(ev.n_strategy > 0).round(4)
    ev["corrective"] = (ev.n_corrective / ev.n_sent).round(4)
    meta = events[["event_id", "company", "announced_at", "d_n", "channel", "speaker", "title", "full_text"]]
    ev = meta.merge(ev, on="event_id", how="left")
    missing = ev[ev.n_sent.isna()].event_id.tolist()
    if missing:
        print(f"[주의] 코딩 문장이 없는 이벤트 {len(missing)}개: {missing}")

    comp = ev.groupby("company", sort=False).agg(
        n_events=("event_id", "size"), n_scored=("n_strategy", lambda s: int((s > 0).sum())),
        **{g: (g, "mean") for g in GROUPS}, corrective=("corrective", "mean"),
    ).reset_index()
    comp["consistency"] = comp.apply(consistency, axis=1)
    comp[list(GROUPS) + ["corrective", "consistency"]] = comp[list(GROUPS) + ["corrective", "consistency"]].round(4)

    out_ev = DATA / "events" / f"response_scores_{args.coder}.csv"
    out_co = DATA / "events" / f"response_company_{args.coder}.csv"
    out_md = DATA / "events" / f"response_table_{args.coder}.md"
    out_sum = DATA / "events" / f"response_scores_summary_{args.coder}.csv"
    ev.to_csv(out_ev, index=False, encoding=enc)
    ev[["event_id", "company", "announced_at", "d_n", "speaker", "title"] + list(GROUPS) + ["corrective"]].round(2).to_csv(
        out_sum, index=False, encoding=enc)
    comp.to_csv(out_co, index=False, encoding=enc)
    out_md.write_text(score_tables(ev, comp, args.coder), encoding="utf-8")
    print(comp.to_string(index=False))
    print(f"\n저장: {out_ev.name}, {out_sum.name}, {out_co.name}, {out_md.name}")


KO = {"deny": "부인", "diminish": "축소", "rebuild": "재건", "bolster": "보강"}


def score_tables(ev: pd.DataFrame, comp: pd.DataFrame, coder: str) -> str:
    """04_codebook.md "계산 예시"와 같은 형식의 기업별 점수표(마크다운)."""
    f = lambda x: "NA" if pd.isna(x) else f"{x:.2f}"  # noqa: E731
    head = ("| 이벤트 | 날짜(D+n) | 채널 | 전략 문장 | " + " | ".join(KO.values()) + " | "
            + " | ".join(f"{k} 점수" for k in KO.values()) + " | 재발 방지 점수 |")
    lines = [f"# 대응 발표 점수표 (coder={coder})", ""]
    for _, c in comp.iterrows():
        e = ev[ev.company == c.company]
        lines += [f"## {c.company}", "", head, "|" + "---|" * 13]
        for _, r in e.iterrows():
            n = lambda k: "" if pd.isna(r[f"n_{k}"]) else str(int(r[f"n_{k}"]))  # noqa: E731
            lines.append(f"| {r.event_id} | {r.announced_at[:10]} (D+{r.d_n}) | {r.channel} | {int(r.n_strategy)} | "
                         + " | ".join(n(k) for k in KO) + " | " + " | ".join(f(r[k]) for k in KO)
                         + f" | {f(r.corrective)} |")
        lines.append("| 평균 | | | | | | | | " + " | ".join(f(c[k]) for k in KO) + f" | {f(c.corrective)} |")
        total = sum(c[k] for k in MAIN)
        p = ", ".join(f(c[k] / total) for k in MAIN) if total else "NA"
        lines += ["", f"p(부인, 축소, 재건) = ({p}), C = {f(c.consistency)}. "
                  f"이벤트 {int(c.n_events)}건 중 전략 문장이 있는 {int(c.n_scored)}건으로 평균.", ""]
    lines += ["## 기업 비교", "", "| 기업 | " + " | ".join(KO.values()) + " | 재발 방지 | 일관성 C |", "|---|---|---|---|---|---|---|"]
    for _, c in comp.iterrows():
        lines.append(f"| {c.company} | " + " | ".join(f(c[k]) for k in KO) + f" | {f(c.corrective)} | {f(c.consistency)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
