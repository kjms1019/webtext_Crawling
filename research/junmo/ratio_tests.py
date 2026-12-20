"""교수님 피드백 반영 2: 부정, 분노 비율의 전후 차이를 비율 검정(G-test)으로 본다.

비교 단위와 지표는 공통 정의 그대로다 (scripts/test_hypotheses.py의 발표 묶음, 전 7일 [e-7, e-1], 후 7일 [e, e+6]).
- 부정 비율 = 부정 / 라벨링한 글 (neg_share). 분노 비율 = 분노 / 부정 글. 보상 비율 = 보상 쟁점 / 분석 대상 글.
검정
1. G-test (2x2, 전/후 x 해당/비해당). 효과크기는 비율 차이(%p)와 Cohen's h. 묶음 전체에 Holm, BH 보정.
2. 같은 날 글은 서로 독립이 아니다(같은 기사, 영상에 몰림). 날짜 단위 과산포 phi = (날짜별 피어슨 카이제곱) / 자유도를
   추정해 G/phi를 F(1, 날짜 수 - 2)로 검정한다 (준이항). 신뢰구간도 sqrt(phi)만큼 넓힌다.
3. 발표 없는 날 (묶음 앞뒤 14일 안)에도 똑같은 검정을 해서 "유의"가 나오는 비율을 비교한다.
4. 유형별 종합: Cochran-Mantel-Haenszel 공통 오즈비(글 단위)와 변량효과 메타분석(DL + HKSJ, 과산포 보정 분산),
   그리고 발표 없는 날 1만 번 뽑기(지역 위약)와의 비교.
5. H1: 정점과 나중(D+91 ~ D+180)의 부정 비율 G-test, 글 수 감소율과 부정 비율 감소율 차이의 7일 블록 부트스트랩.
   정점은 최댓값을 골라 쓴 값이라 감소가 부풀려질 수 있어, 첫 31일(D0 ~ D+30) 전체와도 비교한다.

    ~/.venvs/webtext-bert/bin/python research/junmo/ratio_tests.py [라벨 이름]
라벨 이름: qwen(기본) 또는 data/analysis/junmo/labels_{이름}.csv의 이름 (company, doc_id, neg, anger 칸)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data", ROOT / "data" / "analysis" / "junmo"
CO = ["KT", "LOTTECARD", "COUPANG"]
MIN_N, K, RADIUS, REPS, SEED = 30, 7, 14, 10000, 20261216
METRICS = {"부정 비율": ("n_neg", "n_labeled"), "분노 비율": ("n_anger", "n_neg"), "보상 비율": ("n_comp", "n_docs")}


def daily_counts(label: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig",
                    usecols=["company", "doc_id", "d_n", "label_ok", "in_analysis", "sentiment", "emotion", "issue_comp"])
    d = d[d["label_ok"] == "1"].copy()
    d["d_n"] = pd.to_numeric(d["d_n"], errors="coerce")
    d = d[d["d_n"].between(-14, 180)]
    d["neg"], d["anger"] = (d["sentiment"] == "부정").astype(int), (d["emotion"] == "분노").astype(int)
    if label != "qwen":
        x = pd.read_csv(OUT / f"labels_{label}.csv", encoding="utf-8-sig").drop_duplicates(["company", "doc_id"])
        cols = [c for c in ["neg", "anger"] if c in x.columns]
        n0 = len(d)
        d = d.drop(columns=cols).merge(x[["company", "doc_id"] + cols], on=["company", "doc_id"], how="left")
        assert len(d) == n0 and d[cols].notna().all().all(), "라벨이 빠진 글이 있다"
        if "anger" not in cols:
            d["anger"] = 0
    g = d.assign(n_labeled=1, n_docs=(d["in_analysis"] == "1").astype(int), n_neg=d["neg"], n_anger=d["anger"] * d["neg"],
                 n_comp=(d["issue_comp"] == "1").astype(int)).groupby(["company", "d_n"])[
                     ["n_labeled", "n_docs", "n_neg", "n_anger", "n_comp"]].sum()
    return g.reindex(pd.MultiIndex.from_product([CO, range(-14, 181)], names=["company", "d_n"]), fill_value=0)


def compare(day: pd.DataFrame, x: str, n: str, pre: tuple[int, int], post: tuple[int, int]) -> dict:
    """두 기간의 비율 차이 검정. day는 d_n을 인덱스로 하는 한 기업의 일별 합계."""
    A, B = day.loc[pre[0]:pre[1]], day.loc[post[0]:post[1]]
    x1, n1, x2, n2 = A[x].sum(), A[n].sum(), B[x].sum(), B[n].sum()
    r = {"x_pre": x1, "n_pre": n1, "x_post": x2, "n_post": n2}
    if min(n1, n2) < MIN_N:
        return r
    p1, p2 = x1 / n1, x2 / n2
    r.update(p_pre=p1, p_post=p2, diff=p2 - p1, h=2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1)))
    if x1 + x2 in (0, n1 + n2):
        return r
    G = stats.chi2_contingency([[x1, n1 - x1], [x2, n2 - x2]], correction=False, lambda_="log-likelihood")
    chi, df = 0.0, 0
    for W, p in ((A, p1), (B, p2)):
        W = W[W[n] > 0]
        if 0 < p < 1 and len(W) > 1:
            chi += (((W[x] - W[n] * p) ** 2) / (W[n] * p * (1 - p))).sum()
            df += len(W) - 1
    phi = max(1.0, chi / df) if df else np.nan
    se = np.sqrt(phi * (p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2))
    tc = stats.t.ppf(0.975, df) if df else np.nan
    r.update(G=G.statistic, p=G.pvalue, phi=phi, df_day=df, p_adj=stats.f.sf(G.statistic / phi, 1, df),
             lo=r["diff"] - tc * se, hi=r["diff"] + tc * se)
    return r


def meta(t: pd.DataFrame) -> dict:
    """변량효과 메타분석 (로그 오즈비, DerSimonian-Laird tau2, Hartung-Knapp 신뢰구간)."""
    a, b, c, d = t["x_post"] + .5, t["n_post"] - t["x_post"] + .5, t["x_pre"] + .5, t["n_pre"] - t["x_pre"] + .5
    y, v = np.log(a * d / (b * c)), t["phi"] * (1 / a + 1 / b + 1 / c + 1 / d)
    w = 1 / v; m = (w * y).sum() / w.sum(); Q = (w * (y - m) ** 2).sum(); k = len(y)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (v + tau2); m = (w * y).sum() / w.sum()
    se = np.sqrt((w * (y - m) ** 2).sum() / ((k - 1) * w.sum()))
    tc = stats.t.ppf(.975, k - 1)
    cmh = StratifiedTable([np.array([[r.x_post, r.n_post - r.x_post], [r.x_pre, r.n_pre - r.x_pre]], float)
                           for r in t.itertuples()])
    return {"re_or": np.exp(m), "re_lo": np.exp(m - tc * se), "re_hi": np.exp(m + tc * se),
            "re_p": 2 * stats.t.sf(abs(m / se), k - 1), "I2": max(0, (Q - (k - 1)) / Q) if Q else 0,
            "cmh_or": cmh.oddsratio_pooled, "cmh_p": cmh.test_null_odds().pvalue}


def main(label: str = "qwen") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily = daily_counts(label)
    b = pd.read_csv(DATA / "analysis" / "hypotheses" / "bundles.csv", encoding="utf-8-sig")
    bdays = b.groupby("company")["d_n"].apply(set).to_dict()
    rng = np.random.default_rng(SEED)
    res, plc = [], []
    for m, (x, n) in METRICS.items():
        if label != "qwen" and m == "보상 비율" or daily[x].sum() == 0:
            continue
        for r in b.itertuples():
            res.append({"metric": m, "bundle_id": r.bundle_id, "company": r.company, "d_n": r.d_n,
                        "center": r.type_center, "has_comp": r.has_comp,
                        **compare(daily.loc[r.company], x, n, (r.d_n - K, r.d_n - 1), (r.d_n, r.d_n + K - 1))})
        for co in CO:
            for e in range(-14 + K, 181 - K + 1):  # 앞뒤 7일이 모두 관찰 구간 안인 날만 (상운 A3와 같다)
                if e in bdays[co] or min(abs(e - z) for z in bdays[co]) > RADIUS:
                    continue
                plc.append({"metric": m, "company": co, "d_n": e,
                            **compare(daily.loc[co], x, n, (e - K, e - 1), (e, e + K - 1))})
    res, plc = pd.DataFrame(res), pd.DataFrame(plc)
    for m in res["metric"].unique():
        i = res.index[(res["metric"] == m) & res["p"].notna()]
        for c in ("p", "p_adj"):
            res.loc[i, f"{c}_holm"] = multipletests(res.loc[i, c], method="holm")[1]
            res.loc[i, f"{c}_bh"] = multipletests(res.loc[i, c], method="fdr_bh")[1]
    res.to_csv(OUT / f"gtest_bundles_{label}.csv", index=False, encoding="utf-8-sig")
    plc.to_csv(OUT / f"gtest_ordinary_days_{label}.csv", index=False, encoding="utf-8-sig")

    groups = {"전체": lambda t: t["d_n"] > -99, "재건 중심": lambda t: t["center"] == "재건 중심",
              "방어 중심": lambda t: t["center"] == "방어 중심", "보상 포함": lambda t: t["has_comp"] == 1}
    rows = []
    for m in res["metric"].unique():
        R, P0 = res[(res["metric"] == m) & res["p"].notna()], plc[(plc["metric"] == m) & plc["p"].notna()]
        for gname, f in groups.items():
            t = R[f(R)]
            pools = [P0[(P0["company"] == r.company) & ((P0["d_n"] - r.d_n).abs() <= RADIUS)] for r in t.itertuples()]
            ok = [i for i, q in enumerate(pools) if len(q)]
            idx = [rng.integers(0, len(pools[i]), REPS) for i in ok]
            dr = np.column_stack([pools[i]["diff"].to_numpy()[j] for i, j in zip(ok, idx)])
            sg = np.column_stack([(pools[i]["p"].to_numpy() < .05)[j] for i, j in zip(ok, idx)])
            sa = np.column_stack([(pools[i]["p_adj"].to_numpy() < .05)[j] for i, j in zip(ok, idx)])
            obs = t["diff"].to_numpy()[ok].mean(); mu = dr.mean(1)
            rows.append({"metric": m, "group": gname, "k": len(t), "mean_diff": t["diff"].mean(),
                         "g_sig": int((t["p"] < .05).sum()), "g_sig_holm": int((t["p_holm"] < .05).sum()),
                         "g_sig_down": int(((t["p"] < .05) & (t["diff"] < 0)).sum()),
                         "g_sig_up": int(((t["p"] < .05) & (t["diff"] > 0)).sum()),
                         "adj_sig": int((t["p_adj"] < .05).sum()),
                         "adj_sig_down": int(((t["p_adj"] < .05) & (t["diff"] < 0)).sum()),
                         "adj_sig_up": int(((t["p_adj"] < .05) & (t["diff"] > 0)).sum()),
                         "adj_sig_bh": int((t["p_adj_bh"] < .05).sum()),
                         "median_phi": t["phi"].median(), "max_abs_h": t["h"].abs().max(), "median_abs_h": t["h"].abs().median(),
                         "ordinary_g_sig_rate": sg.mean(), "ordinary_adj_sig_rate": sa.mean(),
                         "ordinary_mean_diff": mu.mean(), "ord_lo": np.percentile(mu, 2.5), "ord_hi": np.percentile(mu, 97.5),
                         "p_vs_ordinary_2s": min(1, 2 * min((mu <= obs).mean(), (mu >= obs).mean())), **meta(t)})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / f"gtest_summary_{label}.csv", index=False, encoding="utf-8-sig")

    h1 = []
    for co in CO:
        d = daily.loc[co]
        n7, x7 = d["n_labeled"].rolling(7, min_periods=1).sum(), d["n_neg"].rolling(7, min_periods=1).sum()
        s = (x7 / n7).where(n7 >= MIN_N).loc[0:30]
        pk = int(s.idxmax())
        for nm, pre in {"정점 7일": (pk - 6, pk), "첫 31일": (0, 30)}.items():
            for m, (x, n) in list(METRICS.items())[:2]:
                if daily[x].sum() == 0:
                    continue
                h1.append({"company": co, "baseline": nm, "window": f"D{pre[0]}~D{pre[1]}", "metric": m,
                           **compare(d, x, n, pre, (91, 180))})
        E, L = d.loc[0:30], d.loc[91:180]
        def blocks(W):  # 7일 블록 부트스트랩
            k = int(np.ceil(len(W) / 7)); st = rng.integers(0, len(W) - 6, (REPS, k))
            i = (st[:, :, None] + np.arange(7)).reshape(REPS, -1)[:, :len(W)]
            return W["n_labeled"].to_numpy()[i].mean(1), W["n_neg"].to_numpy()[i].sum(1) / W["n_labeled"].to_numpy()[i].sum(1)
        (v0, s0), (v1, s1) = blocks(E), blocks(L)
        dv, ds = 1 - v1 / v0, 1 - s1 / s0
        h1.append({"company": co, "baseline": "첫 31일", "metric": "글 수 감소율 - 부정 비율 감소율",
                   "vol_drop": 1 - L["n_labeled"].mean() / E["n_labeled"].mean(),
                   "neg_drop": 1 - (L["n_neg"].sum() / L["n_labeled"].sum()) / (E["n_neg"].sum() / E["n_labeled"].sum()),
                   "diff": float(np.mean(dv - ds)), "lo": np.percentile(dv - ds, 2.5), "hi": np.percentile(dv - ds, 97.5),
                   "neg_drop_lo": np.percentile(ds, 2.5), "neg_drop_hi": np.percentile(ds, 97.5)})
    h1 = pd.DataFrame(h1)
    h1.to_csv(OUT / f"h1_{label}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(summ.round(3).T.to_string()); print(h1.round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
