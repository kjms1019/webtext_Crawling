"""H1 ~ H4 스펙 곡선 분석. 계획은 docs/research/gaeun_spec_curve.md (분석 전 커밋 aa1994a)에 고정했다.

선택지(처치 정의 T, 결과 Y, 창 W, 단위 U, 표본 S)의 모든 조합을 돌려 가설 방향 비율, 단측 유의 비율을 내고
미리 정한 본 스펙과 판정 규칙으로 판정한다. 공통 정의와 공통 스크립트는 바꾸지 않는다.

- 전후 차이는 scripts/test_hypotheses.py와 같은 정의다 (전 [e-k, e-1], 후 [e, e+k-1], 한쪽 라벨링 글 30건 미만이면 빈칸).
  플랫폼 합계(ALL) 7일 neg_share가 공통 bundles.csv 값과 같은지 처음에 확인한다.
- 검정
  - 범주형 T: 처치 묶음의 차이 평균이 0인지 (단위가 묶음이면 t검정, 묶음 x 플랫폼이면 묶음 군집 표준오차).
  - 연속형 T: 차이 ~ T + 기업 고정효과 (+ 플랫폼 고정효과), 묶음 x 플랫폼이면 묶음 군집 표준오차.
  - 비교형 T: 차이 ~ 집단 + 기업 고정효과 (+ 플랫폼 고정효과), 같은 표준오차.
  - 군집 표준오차는 t분포(군집 수 - 1 자유도)로 p를 낸다. 단측 p는 가설 방향 기준이다.
- 처치 묶음이 3개 미만이거나 모형이 풀리지 않으면 "계산 불가"로 남긴다.

실행: python research/gaeun/spec_curve.py
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common_gaeun import DATA, ENC, FIG, MIN_N, md, plt, save, setup_fonts

warnings.filterwarnings("ignore")
PLATFORMS = ["NNEWS", "BOBAE", "YOUTUBE", "BLOG"]
DENY = ["attack_accuser", "denial", "scapegoat"]
DIMINISH = ["excuse", "justification"]
BOLSTER = ["reminder", "ingratiation", "victimage"]
REBUILD = ["compensation", "apology"]


# ---------------------------------------------------------------- 처치 (발표 묶음)
def sentence_counts() -> pd.DataFrame:
    """문장 코딩 final로 발표마다 문장 수를 센다 (대안 점수용)."""
    s = pd.read_csv(DATA / "events" / "response_sentences.csv", encoding="utf-8-sig", dtype=str,
                    keep_default_na=False)
    s = s[s["coder"] == "final"].copy()
    cols = DENY + DIMINISH + BOLSTER + REBUILD + ["corrective"]
    s[cols] = s[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    s["reb"] = (s[REBUILD].sum(axis=1) > 0).astype(int)
    s["acc"] = (s[REBUILD + ["corrective"]].sum(axis=1) > 0).astype(int)
    s["dd"] = (s[DENY + DIMINISH].sum(axis=1) > 0).astype(int)
    s["dfn"] = (s[DENY + DIMINISH + ["victimage"]].sum(axis=1) > 0).astype(int)
    return s.groupby("event_id").agg(n_sent=("sentence", "size"), n_reb=("reb", "sum"), n_acc=("acc", "sum"),
                                     n_dd=("dd", "sum"), n_dfn=("dfn", "sum"))


def treatments() -> pd.DataFrame:
    b = pd.read_csv(DATA / "analysis" / "hypotheses" / "bundles.csv", encoding=ENC)
    sc = sentence_counts()
    rows = []
    for _, r in b.iterrows():
        c = sc.reindex(r["events"].split()).sum()
        rows.append({"bundle_id": r["bundle_id"], "reb_density": c["n_reb"] / c["n_sent"],
                     "acc_density": c["n_acc"] / c["n_sent"], "def_density": c["n_dfn"] / c["n_sent"],
                     "rebuild_center_corr": int(c["n_acc"] > c["n_dd"]), "any_dd": int(c["n_dd"] > 0)})
    b = b.merge(pd.DataFrame(rows), on="bundle_id")
    scored = b["rebuild"].notna()
    b["T_rebuild_center"] = (b["type_center"] == "재건 중심").astype(int)
    b["T_defense_center"] = (b["type_center"] == "방어 중심").astype(int)
    b["T_rebuild_score"] = b["rebuild"]
    b["T_defense_score"] = (b["deny"].fillna(0) + b["diminish"].fillna(0) + b["victimage_share"]).where(scored)
    b["T_apol_or_comp"] = ((b["has_apology"] == 1) | (b["has_comp"] == 1)).astype(int)
    b["T_reb_density"] = b["reb_density"]
    b["T_acc_density"] = b["acc_density"]
    b["T_rebuild_center_corr"] = b["rebuild_center_corr"]
    b["T_any_dd"] = b["any_dd"]
    b["T_def_density"] = b["def_density"]
    b["T_n_elements"] = b["has_apology"] + b["has_comp"] + b["has_corrective"]
    full = (b["has_apology"] == 1) & (b["has_comp"] == 1) & (b["has_corrective"] == 1)
    apol_only = (b["has_apology"] == 1) & (b["has_comp"] == 0) & (b["has_corrective"] == 0)
    b["G_full_vs_apol"] = np.where(full, 1, np.where(apol_only, 0, np.nan))
    b["G_comp_in_apol"] = np.where(b["has_apology"] == 1, b["has_comp"], np.nan)
    b["T_has_comp"] = b["has_comp"]
    return b


# ---------------------------------------------------------------- 결과 (전후 차이)
def kote_daily() -> pd.DataFrame:
    """상운의 KOTE 감정(부정 글)을 기업 x 플랫폼 x d_n으로 센다."""
    k = pd.read_csv(DATA / "analysis" / "c_emotion_labels.csv", encoding=ENC, dtype=str, keep_default_na=False)
    k = k[k["emotion_C"] != ""].assign(d_n=lambda x: pd.to_numeric(x["d_n"]).astype(int),
                                       k_neg=1, k_anger=lambda x: (x["emotion_C"] == "분노").astype(int))
    g = pd.concat([k, k.assign(platform="ALL")]).groupby(["company", "platform", "d_n"])[["k_neg", "k_anger"]].sum()
    return g.reset_index()


def deltas(bundles: pd.DataFrame) -> pd.DataFrame:
    daily = pd.read_csv(DATA / "analysis" / "daily.csv", encoding=ENC)
    daily = daily.merge(kote_daily(), on=["company", "platform", "d_n"], how="left").fillna({"k_neg": 0, "k_anger": 0})
    cnt = ["n_labeled", "n_docs", "n_neg", "n_anger", "n_issue_blame", "n_issue_comp", "k_neg", "k_anger"]

    def ratios(s: pd.Series, k: int) -> dict:
        def div(a: float, b: float) -> float:
            return a / b if b else np.nan
        return {"neg_share": div(s["n_neg"], s["n_labeled"]), "neg_ratio": div(s["n_neg"], s["n_docs"]),
                "anger_llm": div(s["n_anger"], s["n_neg"]), "anger_kote": div(s["k_anger"], s["k_neg"]),
                "blame": div(s["n_issue_blame"], s["n_docs"]), "comp_ratio": div(s["n_issue_comp"], s["n_docs"]),
                "comp_share": div(s["n_issue_comp"], s["n_labeled"]),
                "m_labeled": s["n_labeled"] / k, "m_docs": s["n_docs"] / k}

    rows = []
    for _, b in bundles.iterrows():
        for pf in ["ALL"] + PLATFORMS:
            day = daily[(daily["company"] == b["company"]) & (daily["platform"] == pf)]
            for k in (3, 7, 14):
                pre = day[(day["d_n"] >= b["d_n"] - k) & (day["d_n"] <= b["d_n"] - 1)][cnt].sum()
                post = day[(day["d_n"] >= b["d_n"]) & (day["d_n"] <= b["d_n"] + k - 1)][cnt].sum()
                if min(pre["n_labeled"], post["n_labeled"]) < MIN_N:
                    continue
                rp, rq = ratios(pre, k), ratios(post, k)
                r = {"bundle_id": b["bundle_id"], "company": b["company"], "d_n": b["d_n"], "platform": pf, "W": k}
                for m in ["neg_share", "neg_ratio", "anger_llm", "anger_kote", "blame", "comp_ratio", "comp_share"]:
                    r[m] = rq[m] - rp[m]
                r["logm_labeled"] = np.log((rq["m_labeled"] + 1) / (rp["m_labeled"] + 1))
                r["logm_docs"] = np.log((rq["m_docs"] + 1) / (rp["m_docs"] + 1))
                rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 스펙
HYP = {
    "H1": {"T": [("T_rebuild_center", "cat"), ("T_rebuild_score", "cont"), ("T_apol_or_comp", "cat"),
                 ("T_reb_density", "cont"), ("T_acc_density", "cont"), ("T_rebuild_center_corr", "cat")],
           "Y": ["neg_share", "neg_ratio"], "sign": -1,
           "primary": ("T_rebuild_center", "neg_share", 7, "PF", "all")},
    "H2a": {"T": [("G_full_vs_apol", "cmp"), ("G_comp_in_apol", "cmp"), ("T_n_elements", "cont")],
            "Y": ["neg_share", "neg_ratio"], "sign": -1,
            "primary": ("G_comp_in_apol", "neg_share", 7, "PF", "all")},
    "H2b": {"T": [("T_has_comp", "cat")], "Y": ["comp_ratio", "comp_share"], "sign": +1,
            "primary": ("T_has_comp", "comp_ratio", 7, "PF", "all")},
    "H3-분노": {"T": [("T_defense_center", "cat"), ("T_defense_score", "cont"), ("T_any_dd", "cat"),
                    ("T_def_density", "cont")], "Y": ["anger_llm", "anger_kote"], "sign": +1,
               "primary": ("T_defense_center", "anger_llm", 7, "PF", "all")},
    "H3-책임": {"T": [("T_defense_center", "cat"), ("T_defense_score", "cont"), ("T_any_dd", "cat"),
                    ("T_def_density", "cont")], "Y": ["blame"], "sign": +1,
               "primary": ("T_defense_center", "blame", 7, "PF", "all")},
    "H4": {"T": [("T_defense_center", "cat"), ("T_defense_score", "cont"), ("T_any_dd", "cat"),
                 ("T_def_density", "cont")], "Y": ["logm_labeled", "logm_docs"], "sign": +1,
           "primary": ("T_defense_center", "logm_labeled", 7, "PF", "all")},
}


def fit(data: pd.DataFrame, t: str, kind: str, y: str, unit: str, sign: int) -> dict:
    d = data.dropna(subset=[y, t]).copy()
    if kind == "cat":
        d = d[d[t] == 1]
    n_b = d["bundle_id"].nunique()
    n_treat = n_b if kind == "cat" else int(d.loc[d[t] > 0, "bundle_id"].nunique()) if kind == "cont" else \
        int(min(d.loc[d[t] == 1, "bundle_id"].nunique(), d.loc[d[t] == 0, "bundle_id"].nunique()))
    out = {"n_rows": len(d), "n_bundles": n_b, "n_treated": n_treat}
    if n_treat < 3 or len(d) < 4:
        return {**out, "est": np.nan, "t": np.nan, "p1": np.nan, "p2": np.nan}
    pf_fe = " + C(platform)" if unit == "PF" and d["platform"].nunique() > 1 else ""
    if kind == "cat":  # 계획 3장: 처치 묶음 차이의 평균이 0인지. 묶음 x 플랫폼이면 군집 표준오차만 쓴다
        f, term = f"{y} ~ 1", "Intercept"
    else:
        co_fe = " + C(company)" if d["company"].nunique() > 1 else ""
        f, term = f"{y} ~ {t}{co_fe}{pf_fe}", t
    try:
        if unit == "PF":
            m = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["bundle_id"])[0]},
                                  use_t=True)
            dfree = n_b - 1
        else:
            m = smf.ols(f, d).fit(cov_type="HC1")
            dfree = m.df_resid
        est, se = m.params[term], m.bse[term]
    except Exception:
        return {**out, "est": np.nan, "t": np.nan, "p1": np.nan, "p2": np.nan}
    if not np.isfinite(se) or se == 0:
        return {**out, "est": est, "t": np.nan, "p1": np.nan, "p2": np.nan}
    tv = est / se
    return {**out, "est": est, "t": tv, "p1": float(stats.t.sf(sign * tv, dfree)),
            "p2": float(2 * stats.t.sf(abs(tv), dfree))}


def run(bund: pd.DataFrame, dl: pd.DataFrame) -> pd.DataFrame:
    data = dl.merge(bund[["bundle_id"] + [c for c in bund.columns if c.startswith(("T_", "G_"))]], on="bundle_id")
    rows = []
    for h, spec in HYP.items():
        for (t, kind), y, w, unit, s in itertools.product(spec["T"], spec["Y"], (3, 7, 14), ("ALL", "PF"),
                                                         ("all", "d7")):
            d = data[(data["W"] == w) & ((data["platform"] == "ALL") if unit == "ALL" else (data["platform"] != "ALL"))]
            if s == "d7":
                d = d[d["d_n"] >= 7]
            r = fit(d, t, kind, y, unit, spec["sign"])
            rows.append({"hyp": h, "T": t, "kind": kind, "Y": y, "W": w, "U": unit, "S": s, **r,
                         "primary": (t, y, w, unit, s) == spec["primary"],
                         "dir_ok": (np.sign(r["est"]) == spec["sign"]) if np.isfinite(r.get("est", np.nan)) else np.nan})
    return pd.DataFrame(rows)


def verdict(sp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, g in sp.groupby("hyp", sort=False):
        ok = g[g["t"].notna()]
        pr = g[g["primary"]].iloc[0]
        dir_share = ok["dir_ok"].astype(bool).mean()
        opp_share = ((np.sign(ok["est"]) == -HYP[h]["sign"])).mean()
        sig1 = (ok["p1"] < 0.05).mean()
        sig2 = ((ok["p2"] < 0.05) & ok["dir_ok"].astype(bool)).mean()
        if pr["n_treated"] < 5:
            v = "판단 불가"
        elif pr["p1"] < 0.05 and dir_share >= 0.6:
            v = "완화 기준 지지"
        elif (pr["p1"] < 0.10 and dir_share >= 0.5) or (dir_share >= 0.6 and sig1 >= 0.10):
            v = "경향성 지지"
        else:
            v = "지지 안 됨"
        if opp_share >= 0.6:
            v += " (반대 방향)"
        rows.append({"가설": h, "스펙": len(g), "계산됨": len(ok), "가설 방향 비율": dir_share,
                     "반대 방향 비율": opp_share, "단측 유의 비율": sig1, "양측 유의(가설 방향) 비율": sig2,
                     "본 스펙 효과": pr["est"], "본 스펙 처치 묶음": int(pr["n_treated"]),
                     "본 스펙 단측 p": pr["p1"], "본 스펙 양측 p": pr["p2"], "판정": v})
    return pd.DataFrame(rows)


def figure(sp: pd.DataFrame) -> None:
    setup_fonts()
    FIG.mkdir(exist_ok=True)
    hyps = list(HYP)
    fig, axes = plt.subplots(len(hyps), 1, figsize=(10, 2.3 * len(hyps)))
    for ax, h in zip(axes, hyps):
        g = sp[(sp["hyp"] == h) & sp["t"].notna()].copy()
        g["t_dir"] = g["t"] * HYP[h]["sign"]
        g = g.sort_values("t_dir").reset_index(drop=True)
        col = np.where(g["p1"] < 0.05, "#2f6fb5", np.where(g["p1"] < 0.10, "#7fa7d6", "#bbbbbb"))
        ax.scatter(g.index, g["t_dir"], c=col, s=10)
        p = g[g["primary"]]
        ax.scatter(p.index, p["t_dir"], marker="*", s=140, color="#c0392b", zorder=3, label="본 스펙")
        for yv, ls in [(0, "-"), (1.28, ":"), (1.645, "--")]:
            ax.axhline(yv, color="black", lw=0.6, ls=ls)
        ax.set_title(f"{h}: 스펙 {len(g)}개 (파랑: 단측 p<0.05, 연파랑: p<0.10, 점선: 단측 10%, 5% 기준)", fontsize=9)
        ax.set_ylabel("가설 방향 t")
        ax.set_xticks([])
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "spec_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    bund = treatments()
    dl = deltas(bund)
    # 공통 정의와 같은지 확인: 플랫폼 합계 7일 neg_share 차이
    chk = dl[(dl["platform"] == "ALL") & (dl["W"] == 7)].set_index("bundle_id")["neg_share"]
    ref = bund.set_index("bundle_id")["d7_neg_share"].dropna()
    gap = (chk.reindex(ref.index) - ref).abs().max()
    print(f"공통 bundles.csv와 7일 neg_share 차이 최대: {gap:.2e}")
    assert gap < 1e-6, "공통 정의와 다르다"
    save(bund[["bundle_id", "company", "d_n", "type_center", "rebuild", "reb_density", "acc_density",
               "rebuild_center_corr", "def_density", "any_dd", "has_apology", "has_comp", "has_corrective"]],
         "spec_treatments")
    sp = run(bund, dl)
    save(sp, "spec_all")
    v = verdict(sp)
    save(v, "spec_verdict")
    print(md(v))
    print(md(sp[sp["primary"]][["hyp", "T", "Y", "W", "U", "S", "n_bundles", "n_treated", "est", "t", "p1", "p2"]]))
    by = []
    for h in HYP:
        g = sp[(sp["hyp"] == h) & sp["t"].notna()]
        for dim in ["T", "Y", "W", "U", "S"]:
            for val, x in g.groupby(dim):
                by.append({"hyp": h, "dim": dim, "value": val, "n": len(x), "dir_share": x["dir_ok"].astype(bool).mean(),
                           "sig1_share": (x["p1"] < 0.05).mean()})
    by = pd.DataFrame(by)
    save(by, "spec_by_choice")
    print(md(by, 2))
    figure(sp)


if __name__ == "__main__":
    main()
