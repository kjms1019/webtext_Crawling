"""계보 A. SCCT 대응 전략과 여론 (상운). 공통 1차 검정(docs/15)을 세 방향으로 보완한다.

A1 회귀: 묶음의 전후 7일 neg_share 차이를 전략 점수로 회귀한다. 공통 검정은 유형별 평균만 봤으므로
   기업 고정효과, 발표 전 부정 수준(평균 회귀), 사고 뒤 경과일(log(1 + d_n))을 통제한다. HC3 표준오차.
A2 플랫폼 패널: 묶음 x 플랫폼 행으로 같은 회귀를 하되 묶음 군집 표준오차를 쓴다 (14 문서 A의 지적).
A3 지역 위약(placebo) 비교: 발표일의 차이를 같은 기업, ±14일 안 발표 없는 날의 차이와 비교한다.
   사고 초기에는 발표와 상관없이 부정 비율이 원래 움직이므로, 그 흐름을 넘어서는 변화만 발표와 관련짓는다.
A4 겹침 민감도: 전후 7일 안에 다른 묶음이나 외부 사건이 없는 묶음만, 그리고 외부 사건 수를 통제한 회귀.

입력: DATA/analysis/daily.csv, DATA/analysis/hypotheses/bundles.csv, DATA/events/external_events.csv
출력: DATA/analysis/sangun/a_*.csv, research/sangun/figures/a_*.png

    python research/sangun/a_strategy.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common_sangun import (CO_KO, CO_ORDER, FIG, PF_ORDER, deltas, load_bundles, load_daily, load_external,
                           local_placebo, md, plt, save, setup_fonts)

YS = ["d7_neg_share", "d7_neg_ratio", "d14_neg_share"]
MODELS = {
    "M1 재건": "rebuild + C(company)",
    "M2 재건+통제": "rebuild + corrective + pre7_neg_share + log_dn + C(company)",
    "M3 방어+통제": "defense + corrective + pre7_neg_share + log_dn + C(company)",
    "M4 조합+통제": "has_apology + has_comp + has_corrective + pre7_neg_share + log_dn + C(company)",
}
TERMS = ["rebuild", "defense", "corrective", "has_apology", "has_comp", "has_corrective", "pre7_neg_share", "log_dn"]


def prep(b: pd.DataFrame) -> pd.DataFrame:
    b = b.copy()
    b["defense"] = b["deny"].fillna(0) + b["diminish"].fillna(0)
    b["log_dn"] = np.log1p(b["d_n"])
    return b


def fit(df: pd.DataFrame, y: str, rhs: str, model: str, cluster: str | None = None) -> list[dict]:
    """회귀 한 번의 계수 표 (관심 항만)."""
    d = df.dropna(subset=[y, "rebuild"])
    f = smf.ols(f"{y} ~ {rhs}", data=d)
    r = f.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]}) if cluster else f.fit(cov_type="HC3")
    ci = r.conf_int()
    return [{"y": y, "model": model, "term": t, "coef": r.params[t], "se": r.bse[t], "ci_lo": ci.loc[t, 0],
             "ci_hi": ci.loc[t, 1], "p": r.pvalues[t], "n": int(r.nobs), "r2": r.rsquared}
            for t in TERMS if t in r.params]


def a1_regression(b: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([row for y in YS for m, rhs in MODELS.items() for row in fit(b, y, rhs, m)])


def platform_panel(b: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """묶음 x 플랫폼의 전후 7일 차이."""
    rows = []
    for (co, pf), day in daily[daily["platform"].isin(PF_ORDER)].groupby(["company", "platform"]):
        dl = deltas(day.sort_values("d_n"), 7).set_index("d_n")
        for _, r in b[b["company"] == co].iterrows():
            x = dl.loc[r["d_n"]]
            rows.append({**r[["bundle_id", "company", "d_n", "rebuild", "defense", "corrective", "has_apology",
                              "has_comp", "has_corrective", "log_dn", "type_center"]].to_dict(), "platform": pf,
                         "pre7_neg_share": x["pre_neg_share"], "d7_neg_share": x["d_neg_share"],
                         "pre_n": x["pre_n"], "post_n": x["post_n"]})
    return pd.DataFrame(rows)


def a2_panel(p: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m in ["M2 재건+통제", "M3 방어+통제", "M4 조합+통제"]:
        out += fit(p, "d7_neg_share", MODELS[m] + " + C(platform)", m + "+플랫폼", cluster="bundle_id")
    return pd.DataFrame(out)


def candidates(daily: pd.DataFrame) -> pd.DataFrame:
    """모든 날의 전후 7일 차이 (합계 ALL). 위약 비교의 후보."""
    return pd.concat([deltas(day.sort_values("d_n"), 7).assign(company=co)
                      for co, day in daily[daily["platform"] == "ALL"].groupby("company")], ignore_index=True)


def a3_placebo(b: pd.DataFrame, cand: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """유형별 위약 비교와 묶음별 초과 변화(발표일 차이 - 주변 발표 없는 날 차이 평균)."""
    groups = {"전체": b["rebuild"].notna() | b["rebuild"].isna(),
              "재건 중심": b["type_center"] == "재건 중심", "방어 중심": b["type_center"] == "방어 중심",
              "사과+보상+시정": b["type_combo"] == "사과+보상+시정", "사과+일부": b["type_combo"] == "사과+일부",
              "사과 없음": b["type_combo"] == "사과 없음"}
    rows = [{"group": g, "metric": m, **local_placebo(b, cand.rename(columns={"d_neg_share": "d7_neg_share",
                                                                             "d_neg_ratio": "d7_neg_ratio"}), m, mask)}
            for m in ["d7_neg_share", "d7_neg_ratio"] for g, mask in groups.items()]
    bdays = b.groupby("company")["d_n"].apply(set).to_dict()
    ex = []
    for _, r in b.iterrows():
        c = cand[(cand["company"] == r["company"]) & ((cand["d_n"] - r["d_n"]).abs() <= 14)
                 & ~cand["d_n"].isin(bdays[r["company"]])]["d_neg_share"].dropna()
        ex.append({"bundle_id": r["bundle_id"], "local_mean": c.mean() if len(c) else np.nan, "local_n": len(c)})
    ex = pd.DataFrame(ex)
    return pd.DataFrame(rows), ex


def a4_overlap(b: pd.DataFrame, ext: pd.DataFrame) -> pd.DataFrame:
    """묶음마다 전 7일, 후 7일 안의 외부 사건 수와 ±7일 안의 다른 묶음 수."""
    rows = []
    for _, r in b.iterrows():
        x = ext[ext["company"] == r["company"]]
        o = b[(b["company"] == r["company"]) & (b["bundle_id"] != r["bundle_id"])]
        rows.append({"bundle_id": r["bundle_id"],
                     "n_ext_pre": int(((x["d_n"] >= r["d_n"] - 7) & (x["d_n"] < r["d_n"])).sum()),
                     "n_ext_post": int(((x["d_n"] >= r["d_n"]) & (x["d_n"] <= r["d_n"] + 6)).sum()),
                     "n_other_bundles": int(((o["d_n"] - r["d_n"]).abs() <= 7).sum())})
    o = pd.DataFrame(rows)
    o["isolated"] = ((o["n_ext_pre"] + o["n_ext_post"] + o["n_other_bundles"]) == 0).astype(int)
    return o


def figures(b: pd.DataFrame) -> None:
    setup_fonts()
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"KT": "#d1495b", "LOTTECARD": "#edae49", "COUPANG": "#00798c"}
    for co in CO_ORDER:
        d = b[(b["company"] == co) & b["d7_neg_share"].notna()]
        axes[0].scatter(d["rebuild"], d["d7_neg_share"], label=CO_KO[co], color=colors[co], s=36)
        axes[1].scatter(d["local_mean"], d["d7_neg_share"], label=CO_KO[co], color=colors[co], s=36)
    axes[0].set(xlabel="재건 점수 (묶음 평균)", ylabel="전후 7일 neg_share 차이", title="전략 점수와 부정 변화")
    lim = [-0.3, 0.3]
    axes[1].plot(lim, lim, color="grey", lw=0.8, ls="--")
    axes[1].set(xlabel="주변 발표 없는 날의 평균 차이 (±14일)", ylabel="발표일 차이",
                title="발표일 대 주변 날 (점선 위 = 발표 뒤 더 나빠짐)", xlim=lim, ylim=lim)
    for ax in axes:
        ax.axhline(0, color="grey", lw=0.6)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "a_strategy_scatter.png", dpi=150)
    plt.close(fig)


def main() -> None:
    daily, ext = load_daily(), load_external()
    b = prep(load_bundles())
    cand = candidates(daily)
    # 공통 결과와 같은 정의인지 확인 (묶음 차이 = 그날의 후보 차이)
    chk = b.merge(cand, on=["company", "d_n"])
    assert np.allclose(chk["d7_neg_share"], chk["d_neg_share"], equal_nan=True), "공통 묶음 차이와 정의가 다르다"

    reg = a1_regression(b)
    panel = platform_panel(b, daily)
    pan = a2_panel(panel)
    plc, ex = a3_placebo(b, cand)
    ov = a4_overlap(b, ext)
    b = b.merge(ex, on="bundle_id").merge(ov, on="bundle_id")
    b["excess7_neg_share"] = b["d7_neg_share"] - b["local_mean"]

    # A4: 고립 묶음과 외부 사건 통제 회귀
    iso = b[(b["isolated"] == 1) & b["d7_neg_share"].notna()]
    reg_ext = pd.DataFrame(fit(b, "d7_neg_share", MODELS["M2 재건+통제"] + " + n_ext_pre + n_ext_post",
                               "M2+외부사건") + fit(b, "d7_neg_share", MODELS["M3 방어+통제"] + " + n_ext_pre + n_ext_post",
                                                   "M3+외부사건"))

    save(reg, "a1_regression")
    save(panel, "a2_platform_deltas")
    save(pan, "a2_panel_regression")
    save(plc, "a3_placebo")
    save(pd.concat([reg_ext]), "a4_regression_external")
    keep = ["bundle_id", "events", "type_center", "type_combo", "rebuild", "defense", "corrective", "pre7_neg_share",
            "d7_neg_share", "local_mean", "excess7_neg_share", "n_ext_pre", "n_ext_post", "n_other_bundles", "isolated"]
    save(b[keep], "a_bundles")
    figures(b)

    pd.set_option("display.width", 200)
    sel = reg[reg["term"].isin(["rebuild", "defense", "has_apology", "has_comp", "has_corrective", "pre7_neg_share"])]
    print("\n## A1\n" + md(sel[["y", "model", "term", "coef", "ci_lo", "ci_hi", "p", "n", "r2"]]))
    print("\n## A2\n" + md(pan[["model", "term", "coef", "ci_lo", "ci_hi", "p", "n"]]))
    print("\n## A3\n" + md(plc))
    print("\n## A4 고립 묶음\n" + md(iso[keep]))
    print("\n## A4 회귀\n" + md(reg_ext[["model", "term", "coef", "ci_lo", "ci_hi", "p", "n"]]))
    print("\n## 묶음\n" + md(b[keep]))


if __name__ == "__main__":
    main()
