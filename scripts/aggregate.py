"""processed/docs_labeled.csv와 대응 코딩(events/)으로 analysis/의 세 표를 만든다. 정의는 docs/03_datasets.md.

- analysis/daily.csv: 기업 x 플랫폼(+ALL) x 날짜(D-14 ~ D+180) 1행. 글이 없는 날도 0으로 채운다.
- analysis/event_windows.csv: 발표 x 플랫폼(+ALL) 1행. 전후 3, 7, 14일 비교. H1 ~ H4는 이 표로 검정한다.
- analysis/company_summary.csv: 기업 1행. 전략 점수, 정점, 버즈 지속기간, 재점화, 반감기.

분석 대상은 docs_labeled.csv의 in_analysis=1 행(LLM이 관련이라고 본 글)이다.
비율의 분모: 부정 비율(neg_ratio)과 쟁점 비율은 분석 대상 글 수, 분노, 공포, 불신 비율은 부정 글 수.
neg_share는 분모를 라벨링한 글 전체(주제 필터 통과, label_ok=1)로 바꾼 부정 비율이다. LLM이 중립 글을
관련 없음으로 빼는 경향이 있어 neg_ratio는 정답보다 높게 나온다(정답 test 0.57 대 0.71). neg_share는
정답과 거의 같다(0.557 대 0.557). 수준 비교에는 neg_share를, 전후 차이에는 둘 다 보고한다.
발표일 e의 전 k일은 [e-k, e-1], 후 k일은 [e, e+k-1]이다 (발표 시각이 대부분 날짜 단위라 발표일을 후에 넣는다).

    python scripts/aggregate.py
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, d0  # noqa: E402

OUT = DATA / "analysis"
EV = DATA / "events"
DAYS = range(-14, 181)
ISSUES = ["issue_blame", "issue_comp", "issue_fear", "issue_churn", "issue_lawsuit", "issue_apology", "issue_external"]
EMOTIONS = {"anger": "분노", "fear": "불안과 공포", "distrust": "불신과 냉소"}
STRATS = ["deny", "diminish", "rebuild", "bolster", "corrective"]
WINDOWS = [3, 7, 14]
MIN_N = 30  # 비율을 믿을 최소 글 수 (반감기 계산)
NEG_PEAK_MAX = 30  # 부정 비율 정점은 D0 ~ D+30 안에서 찾는다 (글이 적은 늦은 시기의 튀는 값 제외)


def daily_counts(a: pd.DataFrame) -> pd.DataFrame:
    """라벨링한 글(label_ok=1)을 기업 x 플랫폼(+ALL) x d_n으로 세어 합계 칸(n_*)을 만든다. 빈 날은 0.
    n_docs는 그중 분석 대상(LLM 관련) 글 수, n_labeled는 라벨링한 글 전체 수다."""
    a = a.drop(columns=[c for c in a.columns if c.startswith("n_")]).assign(
                 d_n=a["d_n"].astype(int), n_labeled=1, n_docs=(a["in_analysis"] == "1").astype(int),
                 n_posts=((a["in_analysis"] == "1") & (a["doc_type"] == "post")).astype(int),
                 n_comments=((a["in_analysis"] == "1") & a["doc_type"].isin(["comment", "reply"])).astype(int),
                 n_neg=(a["sentiment"] == "부정").astype(int),
                 n_pos=(a["sentiment"] == "긍정").astype(int),
                 **{f"n_{k}": (a["emotion"] == v).astype(int) for k, v in EMOTIONS.items()},
                 **{f"n_{c}": (a[c] == "1").astype(int) for c in ISSUES})
    cnt = [c for c in a.columns if c.startswith("n_")]
    g = pd.concat([a, a.assign(platform="ALL")]).groupby(["company", "platform", "d_n"])[cnt].sum()
    full = pd.MultiIndex.from_product([g.index.levels[0], g.index.levels[1], list(DAYS)], names=g.index.names)
    return g.reindex(full, fill_value=0).reset_index()


def add_ratios(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """합계 칸(n_*{suffix})으로 비율 칸을 만든다. 분모가 0이면 빈칸."""
    def div(a: str, b: str) -> pd.Series:
        return (df[a + suffix] / df[b + suffix].replace(0, np.nan)).round(4)
    df[f"neg_ratio{suffix}"] = div("n_neg", "n_docs")
    df[f"neg_share{suffix}"] = div("n_neg", "n_labeled")
    df[f"pos_ratio{suffix}"] = div("n_pos", "n_docs")
    for k in EMOTIONS:
        df[f"{k}_ratio{suffix}"] = div(f"n_{k}", "n_neg")
    for c in ISSUES:
        df[f"{c}_ratio{suffix}"] = div(f"n_{c}", "n_docs")
    return df


def make_daily(a: pd.DataFrame) -> pd.DataFrame:
    """daily.csv. 7일 이동평균(_ma7)은 그날 포함 앞 7일의 합으로 낸 비율이고, 언급량은 7일 평균이다."""
    df = daily_counts(a)
    cnt = [c for c in df.columns if c.startswith("n_")]
    roll = df.groupby(["company", "platform"])[cnt].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df = add_ratios(df)
    df[[f"{c}_ma7" for c in cnt]] = roll.to_numpy()
    df = add_ratios(df, "_ma7")
    df["mentions"] = df["n_docs"]
    df["mentions_ma7"] = (df["n_docs_ma7"] / 7).round(2)
    df = df.drop(columns=[f"{c}_ma7" for c in cnt])
    df.insert(3, "date", [(d0(c) + timedelta(days=int(n))).isoformat() for c, n in zip(df["company"], df["d_n"])])
    return df


def window_stats(day: pd.DataFrame, lo: int, hi: int) -> dict:
    """한 기업 x 플랫폼의 일별 합계에서 [lo, hi] 구간의 비율과 하루 평균 언급량."""
    w = day[(day["d_n"] >= lo) & (day["d_n"] <= hi)]
    s = w[[c for c in w.columns if c.startswith("n_")]].sum()
    n, neg = s["n_docs"], s["n_neg"]
    r = {"n": int(n), "days": len(w), "mentions": round(n / len(w), 2) if len(w) else np.nan,
         "neg": s["n_neg"] / n if n else np.nan,
         "neg_share": s["n_neg"] / s["n_labeled"] if s["n_labeled"] else np.nan}
    r.update({k: s[f"n_{k}"] / neg if neg else np.nan for k in EMOTIONS})
    r.update({c: s[f"n_{c}"] / n if n else np.nan for c in ISSUES})
    return r


def event_file(name: str) -> Path:
    """events/ 파일 경로. 드라이브에는 최종본 이름 앞에 ★가 붙어 있어 둘 다 찾는다."""
    for p in (EV / name, EV / f"★{name}"):
        if p.exists():
            return p
    raise SystemExit(f"{EV}에 {name}(또는 ★{name})이 없습니다.")


def load_events() -> pd.DataFrame:
    """대응 발표와 발표별 전략 점수."""
    ev = pd.read_csv(event_file("response_scores_summary_final.csv"), encoding="utf-8-sig")
    ev["d_n"] = ev["d_n"].astype(int)
    return ev


def overlaps(ev: pd.DataFrame, ext: pd.DataFrame, row: pd.Series, k: int = 7) -> list[str]:
    """발표 전후 k일 안의 다른 발표(같은 기업)와 외부 사건(같은 기업이나 ALL)."""
    co, e = row["company"], row["d_n"]
    same = ev[(ev["company"] == co) & (ev["event_id"] != row["event_id"]) & ((ev["d_n"] - e).abs() <= k)]
    x = ext[ext["company"].isin([co, "ALL"])]
    xd = (pd.to_datetime(x["date"]) - pd.Timestamp(d0(co))).dt.days
    return same["event_id"].tolist() + x.loc[(xd - e).abs() <= k, "ext_id"].tolist()


def make_event_windows(daily: pd.DataFrame) -> pd.DataFrame:
    """event_windows.csv. 발표 x 플랫폼(+ALL)마다 전후 3, 7, 14일의 값과 차이(delta = 후 - 전)."""
    ev, ext = load_events(), pd.read_csv(EV / "external_events.csv", encoding="utf-8-sig")
    metrics = ["mentions", "neg", "neg_share", *EMOTIONS, *ISSUES]
    rows = []
    for _, e in ev.iterrows():
        near = overlaps(ev, ext, e)
        for pf, day in daily[daily["company"] == e["company"]].groupby("platform"):
            row = {"event_id": e["event_id"], "company": e["company"], "platform": pf, "d_n": e["d_n"],
                   "announced_at": e["announced_at"], "speaker": e["speaker"],
                   **{s: e[s] for s in STRATS}}
            for k in WINDOWS:
                pre = window_stats(day, e["d_n"] - k, e["d_n"] - 1)
                post = window_stats(day, e["d_n"], e["d_n"] + k - 1)
                row[f"n_pre{k}"], row[f"n_post{k}"] = pre["n"], post["n"]
                for m in metrics:
                    name = m if m in ("mentions", "neg_share") else f"{m}_ratio"
                    if k == 7:
                        row[f"pre7_{name}"] = round(pre[m], 4)
                        row[f"post7_{name}"] = round(post[m], 4)
                    row[f"delta{k}_{name}"] = round(post[m] - pre[m], 4)
            row["overlap_flag"] = int(bool(near))
            row["overlap_with"] = " ".join(near)
            rows.append(row)
    return pd.DataFrame(rows)


def first_day(s: pd.Series, cond: pd.Series, after: int) -> float:
    """d_n이 after보다 큰 날 중 cond가 처음 참인 d_n. 없으면 NaN."""
    hit = s[(s > after) & cond]
    return float(hit.iloc[0]) if len(hit) else np.nan


def make_company_summary(daily: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """company_summary.csv. 시계열 지표는 모든 플랫폼을 합친(ALL) 7일 이동평균으로 낸다."""
    strat = pd.read_csv(event_file("response_company_final.csv"), encoding="utf-8-sig").set_index("company")
    rows = []
    for co, d in daily[daily["platform"] == "ALL"].groupby("company"):
        d = d.sort_values("d_n").reset_index(drop=True)
        dn, m = d["d_n"], d["mentions_ma7"]
        ip = int(m[dn >= 0].idxmax())
        peak, peak_d = m[ip], int(dn[ip])
        end10 = first_day(dn, m < 0.1 * peak, peak_d)
        end20 = first_day(dn, m < 0.2 * peak, peak_d)
        reignite = 0
        if not np.isnan(end10):
            above = (m >= 0.3 * peak) & (dn > end10)
            reignite = int((above & ~above.shift(fill_value=False)).sum())
        base = d.loc[dn < 0, "mentions"].mean()
        half_m = first_day(dn, m - base <= (peak - base) / 2, peak_d)

        n7 = d["n_labeled"].rolling(7, min_periods=1).sum()
        neg7 = d["neg_share_ma7"].where(n7 >= MIN_N)
        pre = d[dn < 0]
        neg_base = pre["n_neg"].sum() / pre["n_labeled"].sum() if pre["n_labeled"].sum() >= MIN_N else np.nan
        jn = int(neg7[(dn >= 0) & (dn <= NEG_PEAK_MAX)].idxmax())
        neg_peak, neg_peak_d = neg7[jn], int(dn[jn])
        half_neg = (first_day(dn, neg7 - neg_base <= (neg_peak - neg_base) / 2, neg_peak_d)
                    if not np.isnan(neg_base) else np.nan)

        c = a[a["company"] == co]
        iss = {i: (c[i] == "1").mean() for i in ISSUES}
        rows.append({
            "company": co, **strat.loc[co, ["n_events", *STRATS, "consistency"]].to_dict(),
            "n_labeled": int(d["n_labeled"].sum()), "n_docs": len(c),
            "neg_ratio": round((c["sentiment"] == "부정").mean(), 4),
            "neg_share": round(d["n_neg"].sum() / d["n_labeled"].sum(), 4),
            "anger_ratio": round((c["emotion"] == "분노").sum() / max((c["sentiment"] == "부정").sum(), 1), 4),
            "peak_mentions_ma7": round(peak, 1), "peak_d_n": peak_d,
            "peak_mentions_day": int(d.loc[dn >= 0, "mentions"].max()),
            "peak_mentions_day_d_n": int(dn[d.loc[dn >= 0, "mentions"].idxmax()]),
            "buzz_end10_d_n": end10, "buzz_end20_d_n": end20, "reignitions": reignite,
            "top_issue": max(iss, key=iss.get), "issue_churn_ratio": round(iss["issue_churn"], 4),
            "baseline_mentions": round(base, 2), "halflife_mentions_days": half_m - peak_d,
            "baseline_neg_share": round(neg_base, 4) if not np.isnan(neg_base) else np.nan,
            "peak_neg_share_ma7": round(neg_peak, 4), "peak_neg_d_n": neg_peak_d,
            "halflife_neg_days": half_neg - neg_peak_d,
        })
    return pd.DataFrame(rows)


def main() -> None:
    """세 표를 만들어 DATA/analysis/에 저장한다."""
    docs = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False,
                       encoding=CONFIG["encoding"])
    a = docs[docs["in_analysis"] == "1"]
    OUT.mkdir(parents=True, exist_ok=True)
    daily = make_daily(docs[docs["label_ok"] == "1"])
    ew = make_event_windows(daily)
    cs = make_company_summary(daily, a)
    for name, df in [("daily", daily), ("event_windows", ew), ("company_summary", cs)]:
        df.to_csv(OUT / f"{name}.csv", index=False, encoding=CONFIG["encoding"])
        print(f"저장: {OUT / f'{name}.csv'} ({len(df):,}행)")


if __name__ == "__main__":
    main()
