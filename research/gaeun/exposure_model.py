"""사후 탐색 분석: 일별 노출 모형. 계획은 docs/research/gaeun_exposure_model.md (분석 전 커밋 4870518).

모든 발표 묶음과 외부 사건을 한 회귀식에 동시에 넣어, 몰려 있는 발표의 몫을 나눈다.
y = 관심 노출 변수 + 발표 수(A) + 외부 사건 수(E) + 기업x플랫폼 고정효과 + 기업x플랫폼별 시간 스플라인 + 요일
비율 결과는 분모 글 수 가중 WLS, 언급량은 OLS. 표준오차는 기업 x 주 군집.

실행: python research/gaeun/exposure_model.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common_gaeun import DATA, ENC, d0, md, save
from spec_curve import PLATFORMS, treatments

warnings.filterwarnings("ignore")
K = 7
MIN_DEN = 10

# 가설: 결과, 분모(가중치), 관심 변수, 같이 넣는 변수, 기대 부호
MODELS = {
    "H1": ("neg_share", "n_labeled", "R", ["D"], -1),
    "H2a": ("neg_share", "n_labeled", "Cc", ["R"], -1),
    "H2b": ("comp_ratio", "n_docs", "Cc", ["R"], +1),
    "H3-분노": ("anger_ratio_", "n_neg", "D", ["R"], +1),
    "H3-책임": ("blame_ratio", "n_docs", "D", ["R"], +1),
    "H4": ("log_m", None, "D", ["R"], +1),
}


def exposures(bund: pd.DataFrame, shift: int = 0) -> pd.DataFrame:
    """기업 x d_n마다 노출 변수. shift는 발표 날을 옮기는 일수 (위약은 -14)."""
    ext = pd.read_csv(DATA / "events" / "external_events.csv", encoding=ENC)
    rows = []
    for co in ["KT", "LOTTECARD", "COUPANG"]:
        days = pd.DataFrame({"company": co, "d_n": np.arange(-14, 181)})
        days[["A", "R", "D", "Cc", "E"]] = 0.0
        for _, b in bund[bund["company"] == co].iterrows():
            s = int(b["d_n"]) + shift
            m = (days["d_n"] >= s) & (days["d_n"] <= s + K - 1)
            days.loc[m, "A"] += 1
            days.loc[m, "R"] += np.nan_to_num(b["reb_density"])
            days.loc[m, "D"] += np.nan_to_num(b["def_density"])
            days.loc[m, "Cc"] += b["has_comp"]
        for _, x in ext[ext["company"].isin([co, "ALL"])].iterrows():
            s = (pd.Timestamp(x["date"]) - pd.Timestamp(d0(co))).days
            days.loc[(days["d_n"] >= s) & (days["d_n"] <= s + K - 1), "E"] += 1
        rows.append(days)
    return pd.concat(rows, ignore_index=True)


def panel(platforms: list[str]) -> pd.DataFrame:
    d = pd.read_csv(DATA / "analysis" / "daily.csv", encoding=ENC)
    d = d[d["platform"].isin(platforms)].copy()
    d["neg_share"] = d["n_neg"] / d["n_labeled"].replace(0, np.nan)
    d["comp_ratio"] = d["n_issue_comp"] / d["n_docs"].replace(0, np.nan)
    d["anger_ratio_"] = d["n_anger"] / d["n_neg"].replace(0, np.nan)
    d["blame_ratio"] = d["n_issue_blame"] / d["n_docs"].replace(0, np.nan)
    d["log_m"] = np.log1p(d["n_labeled"])
    d["cp"] = d["company"] + "_" + d["platform"]
    d["dow"] = pd.to_datetime(d["date"]).dt.dayofweek
    d["cluster"] = d["company"] + "_" + (d["d_n"] // 7).astype(str)
    return d


def fit(d: pd.DataFrame, ex: pd.DataFrame, h: str, df_spline: int) -> dict:
    y, den, x, others, sign = MODELS[h]
    data = d.merge(ex, on=["company", "d_n"])
    if den:
        data = data[data[den] >= MIN_DEN]
    data = data.dropna(subset=[y])
    fe = "C(cp) + C(cp):bs(d_n, df=%d)" % df_spline if data["cp"].nunique() > 1 else "bs(d_n, df=%d)" % df_spline
    if data["cp"].nunique() == data["company"].nunique():  # 플랫폼 합계 계열: 기업마다 스플라인
        fe = f"C(company) + C(company):bs(d_n, df={df_spline})"
    f = f"{y} ~ {x} + {' + '.join(others)} + A + E + {fe} + C(dow)"
    g = pd.factorize(data["cluster"])[0]
    model = smf.wls(f, data, weights=data[den]) if den else smf.ols(f, data)
    m = model.fit(cov_type="cluster", cov_kwds={"groups": g})
    est, se = m.params[x], m.bse[x]
    z = est / se
    return {"hyp": h, "y": y, "x": x, "n": int(m.nobs), "clusters": len(set(g)), "est": est, "se": se, "z": z,
            "p1": float(stats.norm.sf(sign * z)), "p2": float(2 * stats.norm.sf(abs(z))),
            "dir_ok": bool(np.sign(est) == sign), "A_est": m.params["A"], "E_est": m.params["E"]}


def main() -> None:
    bund = treatments()
    ex, ex_pl = exposures(bund), exposures(bund, shift=-14)
    pf, al = panel(PLATFORMS), panel(["ALL"])
    rows = []
    for h in MODELS:
        for name, d, e, k in [("본 모형", pf, ex, 4), ("민감도1 합계 계열", al, ex, 4),
                              ("민감도2 스플라인 6", pf, ex, 6), ("위약 -14일", pf, ex_pl, 4)]:
            rows.append({"spec": name, **fit(d, e, h, k)})
    res = pd.DataFrame(rows)
    save(res, "exposure_results")
    print(md(res[["hyp", "spec", "n", "clusters", "est", "se", "p1", "p2", "dir_ok"]]))
    out = []
    for h, g in res.groupby("hyp", sort=False):
        main_, s1, s2, pl = (g[g["spec"] == s].iloc[0] for s in
                             ["본 모형", "민감도1 합계 계열", "민감도2 스플라인 6", "위약 -14일"])
        same = s1["dir_ok"] and s2["dir_ok"]
        if main_["p1"] < 0.05 and same and not pl["p1"] < 0.05:
            v = "탐색적 지지"
        elif main_["p1"] < 0.10 and same:
            v = "탐색적 경향"
        else:
            v = "지지 안 됨"
        if (not main_["dir_ok"]) and main_["p2"] < 0.05:
            v += " (반대 방향 유의)"
        if pl["p1"] < 0.05:
            v += " (위약도 유의)"
        out.append({"가설": h, "본 모형 계수": main_["est"], "단측 p": main_["p1"], "양측 p": main_["p2"],
                    "합계 계열 방향": s1["dir_ok"], "스플라인6 방향": s2["dir_ok"], "위약 단측 p": pl["p1"],
                    "판정": v})
    out = pd.DataFrame(out)
    save(out, "exposure_verdict")
    print(md(out))


if __name__ == "__main__":
    main()
