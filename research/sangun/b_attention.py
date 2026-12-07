"""계보 B. 관심 주기와 버즈 (상운). 14 문서 B의 전처리 변경을 적용해 관심 지표를 다시 만든다.

언급량 정의 (in_analysis는 그대로 두고 새 이름을 붙인다)
- v_llm     : in_analysis=1 (공통 mentions와 같음. LLM이 관련이라고 본 글)
- v_topic   : in_analysis_B. 주제 필터 통과(relevant=1), 중복 아님. LLM 관련 판정과 라벨 성공 여부를 묻지 않는다.
              관심은 감성과 무관하므로 이 계보의 본 지표로 쓴다.
- v_dup     : relevant=1 전체 (퍼 나른 중복 포함). 같은 글을 퍼 나르는 것도 관심의 크기다.
- v_commerce: topic_flag가 광고, 보상후기인 글. 사고 이후 상업적 관심.
- v_company : relevant=1 + topic_flag "사고전_무관". 사고와 무관한 글까지 넣은 기업 전체 언급량 (기준선용).
모두 d_n -14 ~ 180, 기업 x 플랫폼(+ALL) x 일.

분석
B1 버즈 지표: 정의마다 정점, 버즈 종료(7일 평균이 정점의 10%, 20% 아래), 반감기, 재점화 (공통 정의와 같은 규칙).
B2 플랫폼 정규화: 플랫폼마다 자기 정점 대비 비율로 바꿔 정점 시점과 지속기간을 비교한다.
B3 이중 지수 감쇠 (Candia et al. 2019): 정점 뒤 일별 언급량 / 정점 = w e^(-a t) + (1 - w) e^(-b t). 단일 지수와 AIC 비교.
B4 H5 재검정: 언급량(v_topic)과 neg_share의 절반 회복 일수를 기업 x 플랫폼마다 비교한다 (공통 h5와 같은 규칙).
B5 재점화(H4): (1) 발표 묶음 전후 7일 언급량 로그비를 유형별로, 주변 발표 없는 날과 비교 (지역 위약).
              (2) 급등일을 찾아 [급등일 - 2, 급등일 + 1] 안의 발표, 외부 사건과 짝짓고 그날 가장 큰 글 묶음의 제목을 붙인다.
B6 기업 비교 명제: 일관성과 버즈 지속기간을 언급량 정의마다 다시 본다.

입력: DATA/processed/docs_labeled.csv, DATA/analysis/daily.csv, DATA/analysis/hypotheses/bundles.csv, DATA/events/
출력: DATA/analysis/sangun/b_*.csv, research/sangun/figures/b_*.png

    python research/sangun/b_attention.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from common_sangun import (CO_KO, CO_ORDER, DAYS, DATA, ENC, FIG, PF_KO, PF_ORDER, deltas, load_bundles, load_daily,
                           load_docs, load_external, local_placebo, md, plt, save, setup_fonts)

VARIANTS = ["v_llm", "v_topic", "v_dup", "v_commerce", "v_company"]
VAR_KO = {"v_llm": "LLM 관련(공통)", "v_topic": "주제 필터(B 본 지표)", "v_dup": "중복 포함",
          "v_commerce": "광고와 보상후기", "v_company": "기업 전체"}
PEAK_MAX = 60  # 정점은 D0 ~ D+60 안에서 찾는다
SURGE_RATIO, SURGE_SHARE = 2.0, 0.05  # 급등일: 직전 7일 평균의 2배 이상이고 기업 최대 일 언급량의 5% 이상


def attention_daily(d: pd.DataFrame) -> pd.DataFrame:
    """언급량 정의마다 기업 x 플랫폼(+ALL) x d_n 글 수. 빈 날은 0."""
    d = d[d["d_n"].between(DAYS[0], DAYS[-1])].copy()
    rel = d["relevant"] == "1"
    d["v_llm"] = (d["in_analysis"] == "1").astype(int)
    d["v_topic"] = (rel & (d["dup_of"] == "")).astype(int)
    d["v_dup"] = rel.astype(int)
    d["v_commerce"] = d["topic_flag"].isin(["광고", "보상후기"]).astype(int)
    d["v_company"] = (rel | (d["topic_flag"] == "사고전_무관")).astype(int)
    d["d_n"] = d["d_n"].astype(int)
    g = pd.concat([d, d.assign(platform="ALL")]).groupby(["company", "platform", "d_n"])[VARIANTS].sum()
    full = pd.MultiIndex.from_product([CO_ORDER, PF_ORDER + ["ALL"], list(DAYS)], names=g.index.names)
    return g.reindex(full, fill_value=0).reset_index()


def first_after(dn: pd.Series, cond: pd.Series, after: int) -> float:
    hit = dn[(dn > after) & cond]
    return float(hit.iloc[0]) if len(hit) else np.nan


def buzz(dn: pd.Series, y: pd.Series) -> dict:
    """공통 company_summary와 같은 규칙의 버즈 지표. y는 일별 글 수."""
    dn, y = dn.reset_index(drop=True), y.reset_index(drop=True).astype(float)
    m = y.rolling(7, min_periods=1).mean()
    post = (dn >= 0) & (dn <= PEAK_MAX)
    if m[post].max() <= 0:
        return {}
    ip = int(m[post].idxmax())
    peak, pd_ = m[ip], int(dn[ip])
    end10, end20 = first_after(dn, m < 0.1 * peak, pd_), first_after(dn, m < 0.2 * peak, pd_)
    reig = 0
    if not np.isnan(end10):
        above = (m >= 0.3 * peak) & (dn > end10)
        reig = int((above & ~above.shift(fill_value=False)).sum())
    base = y[dn < 0].mean()
    half = first_after(dn, m - base <= (peak - base) / 2, pd_)
    tot = y[dn >= 0].sum()
    return {"total": int(y.sum()), "baseline_per_day": round(base, 2), "peak_ma7": round(peak, 1), "peak_d_n": pd_,
            "buzz_end10_d_n": end10, "buzz_end20_d_n": end20, "halflife_days": half - pd_, "reignitions": reig,
            "share_first30": round(y[(dn >= 0) & (dn <= 30)].sum() / tot, 3) if tot else np.nan}


def b1_buzz(att: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (co, pf), g in att.groupby(["company", "platform"]):
        g = g.sort_values("d_n")
        for v in VARIANTS:
            r = buzz(g["d_n"], g[v])
            if r:
                rows.append({"company": co, "platform": pf, "variant": v, **r})
    return pd.DataFrame(rows)


def variant_corr(att: pd.DataFrame) -> pd.DataFrame:
    """정의 사이 일별 언급량의 Spearman 상관 (ALL, D0 이후). 정의를 바꿔도 모양이 같은지."""
    rows = []
    for co, g in att[(att["platform"] == "ALL") & (att["d_n"] >= 0)].groupby("company"):
        for v in ["v_llm", "v_dup", "v_company", "v_commerce"]:
            rows.append({"company": co, "pair": f"v_topic - {v}", "spearman": spearmanr(g["v_topic"], g[v])[0]})
    return pd.DataFrame(rows)


def dexp(t: np.ndarray, w: float, a: float, b: float) -> np.ndarray:
    return w * np.exp(-a * t) + (1 - w) * np.exp(-b * t)


def sexp(t: np.ndarray, a: float) -> np.ndarray:
    return np.exp(-a * t)


def b3_decay(att: pd.DataFrame, v: str = "v_topic") -> tuple[pd.DataFrame, dict]:
    """정점 뒤 일별 언급량(정점 대비)에 이중 지수와 단일 지수를 맞춘다. 정점은 D0 ~ D+60의 최대 일."""
    rows, curves = [], {}
    for (co, pf), g in att.groupby(["company", "platform"]):
        g = g.sort_values("d_n")
        win = g[(g["d_n"] >= 0) & (g["d_n"] <= PEAK_MAX)]
        if win[v].max() < 20:
            continue
        pk = int(win.loc[win[v].idxmax(), "d_n"])
        s = g[g["d_n"] >= pk]
        t, y = (s["d_n"] - pk).to_numpy(float), (s[v] / s[v].iloc[0]).to_numpy(float)
        n = len(t)
        try:
            p2, _ = curve_fit(dexp, t, y, p0=[0.8, 0.5, 0.02], bounds=([0, 1e-4, 1e-5], [1, 10, 1]), maxfev=20000)
            if p2[1] < p2[2]:  # a가 빠른 쪽이 되게 맞춘다
                p2 = np.array([1 - p2[0], p2[2], p2[1]])
            p1, _ = curve_fit(sexp, t, y, p0=[0.2], bounds=([1e-5], [10]))
        except RuntimeError:
            continue
        rss2, rss1 = ((y - dexp(t, *p2)) ** 2).sum(), ((y - sexp(t, *p1)) ** 2).sum()
        aic2, aic1 = n * np.log(rss2 / n) + 6, n * np.log(rss1 / n) + 2
        rows.append({"company": co, "platform": pf, "peak_d_n": pk, "peak_count": int(s[v].iloc[0]),
                     "w_fast": p2[0], "a_fast": p2[1], "b_slow": p2[2], "halflife_fast_days": np.log(2) / p2[1],
                     "halflife_slow_days": np.log(2) / p2[2], "a_single": p1[0],
                     "halflife_single_days": np.log(2) / p1[0], "aic_double": aic2, "aic_single": aic1,
                     "double_better": int(aic2 + 2 < aic1),
                     "r2_double": 1 - rss2 / ((y - y.mean()) ** 2).sum()})
        curves[(co, pf)] = (t, y, p2, p1)
    return pd.DataFrame(rows), curves


def half_recovery(dn: pd.Series, y: pd.Series, n7: pd.Series | None = None) -> dict:
    """공통 h5와 같은 규칙: 정점(D0 ~ D+30)에서 나중 수준(D+91 ~ D+180 평균)까지 거리의 절반을 처음 지난 날 - 정점."""
    dn, y = dn.reset_index(drop=True), y.reset_index(drop=True)
    if n7 is not None:
        y = y.where(n7.reset_index(drop=True) >= 30)
    early = y[(dn >= 0) & (dn <= 30)]
    if early.dropna().empty:
        return {"peak_d_n": np.nan, "peak": np.nan, "late": np.nan, "half_days": np.nan}
    ip = int(early.idxmax())
    late = y[(dn >= 91) & (dn <= 180)].mean()
    half = first_after(dn, y <= y[ip] - (y[ip] - late) / 2, int(dn[ip]))
    return {"peak_d_n": int(dn[ip]), "peak": y[ip], "late": late, "half_days": half - dn[ip]}


def b4_h5(att: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (co, pf), g in att.groupby(["company", "platform"]):
        g = g.sort_values("d_n")
        dd = daily[(daily["company"] == co) & (daily["platform"] == pf)].sort_values("d_n")
        a = half_recovery(g["d_n"], g["v_topic"].rolling(7, min_periods=1).mean())
        n7 = dd["n_labeled"].rolling(7, min_periods=1).sum()
        ng = half_recovery(dd["d_n"], dd["neg_share_ma7"], n7)
        rows.append({"company": co, "platform": pf, "att_peak_d_n": a["peak_d_n"],
                     "att_drop_pct": 100 * (1 - a["late"] / a["peak"]) if a["peak"] else np.nan,
                     "att_half_days": a["half_days"], "neg_peak_d_n": ng["peak_d_n"], "neg_peak": ng["peak"],
                     "neg_late": ng["late"], "neg_drop_pct": 100 * (1 - ng["late"] / ng["peak"]) if ng["peak"] else np.nan,
                     "neg_half_days": ng["half_days"]})
    r = pd.DataFrame(rows)
    r["h5_direction"] = np.where(r[["att_half_days", "neg_half_days"]].isna().any(axis=1), "판정 불가",
                                 np.where(r["att_half_days"] < r["neg_half_days"], "관심이 먼저 식음",
                                          np.where(r["att_half_days"] > r["neg_half_days"], "부정이 먼저 식음", "같음")))
    return r


def b5_bundles(att: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """묶음 전후 7일 v_topic 언급량 로그비, 유형별 지역 위약 비교."""
    cand = []
    for co, g in att[att["platform"] == "ALL"].groupby("company"):
        g = g.sort_values("d_n").assign(n_labeled=lambda x: x["v_topic"], n_neg=0, n_docs=1)
        dl = deltas(g, 7)
        # 사고 전 글이 거의 없는 묶음도 관심 변화는 볼 수 있게, 언급량은 글 수 제한을 두지 않는다
        pre, post = g.set_index("d_n")["v_topic"].rolling(7).sum().shift(1), \
            g.set_index("d_n")["v_topic"].iloc[::-1].rolling(7).sum().iloc[::-1]
        dl["d7_log_att"] = np.log((post / 7 + 1) / (pre / 7 + 1)).to_numpy()
        cand.append(dl[["d_n", "d7_log_att"]].assign(company=co))
    cand = pd.concat(cand, ignore_index=True)
    b = b.merge(cand, on=["company", "d_n"], how="left")
    groups = {"전체": pd.Series(True, index=b.index), "재건 중심": b["type_center"] == "재건 중심",
              "방어 중심": b["type_center"] == "방어 중심", "사과+보상+시정": b["type_combo"] == "사과+보상+시정",
              "D+7 이후 방어 중심": (b["type_center"] == "방어 중심") & (b["d_n"] >= 7),
              "D+7 이후 재건 중심": (b["type_center"] == "재건 중심") & (b["d_n"] >= 7)}
    rows = [{"group": g, "metric": "d7_log_att", **local_placebo(b, cand, "d7_log_att", m)} for g, m in groups.items()]
    return pd.DataFrame(rows), b[["bundle_id", "events", "type_center", "type_combo", "d_n", "d7_log_att"]]


def top_unit(docs: pd.DataFrame, co: str, dn: int) -> str:
    """그날 주제 필터를 통과한 글이 가장 많이 달린 기사, 영상, 본글의 제목 (급등 원인을 읽기 위한 것)."""
    x = docs[(docs["company"] == co) & (docs["d_n"] == dn) & (docs["relevant"] == "1") & (docs["dup_of"] == "")]
    if x.empty:
        return ""
    u = x["unit_id"].value_counts()
    r = x[x["unit_id"] == u.index[0]].iloc[0]
    t = r["src_title"] or r["title"]
    return f"{r['platform']} {u.iloc[0]}건: {t[:60]}"


def b5_surges(att: pd.DataFrame, b: pd.DataFrame, ext: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """급등일(v_topic, ALL)을 찾고 [그날 - 2, 그날 + 1] 안의 발표와 외부 사건을 붙인다 (발표 전날 보도로 먼저 오르는 경우를
    잡으려고 하루 뒤까지 본다). 이어진 급등일은 첫날만 센다."""
    rows = []
    for co, g in att[att["platform"] == "ALL"].groupby("company"):
        g = g.sort_values("d_n").reset_index(drop=True)
        y = g["v_topic"].astype(float)
        prev = y.rolling(7).mean().shift(1)
        hit = (y >= SURGE_RATIO * prev) & (y >= SURGE_SHARE * y.max()) & (g["d_n"] >= 1)
        start = hit & ~hit.shift(fill_value=False)
        for i in g.index[start]:
            e = int(g.loc[i, "d_n"])
            bb = b[(b["company"] == co) & b["d_n"].between(e - 2, e + 1)]
            xx = ext[(ext["company"] == co) & ext["d_n"].between(e - 2, e + 1)]
            trig = ("발표+외부" if len(bb) and len(xx) else "발표" if len(bb) else "외부 사건" if len(xx) else "없음")
            rows.append({"company": co, "d_n": e, "count": int(y[i]), "prev7_mean": round(prev[i], 1),
                         "ratio": round(y[i] / prev[i], 2) if prev[i] else np.inf, "trigger": trig,
                         "bundles": " ".join(bb["bundle_id"]), "bundle_type": " ".join(bb["type_center"]),
                         "external": " / ".join(xx["ext_id"] + " " + xx["title"]),
                         "top_unit": top_unit(docs, co, e)})
    return pd.DataFrame(rows)


def b6_proposition(buzz_df: pd.DataFrame) -> pd.DataFrame:
    co = pd.read_csv(DATA / "events" / "★response_company_final.csv", encoding=ENC).set_index("company")
    x = buzz_df[buzz_df["platform"] == "ALL"].pivot(index="company", columns="variant", values="buzz_end10_d_n")
    x = x[VARIANTS].add_prefix("end10_")
    x.insert(0, "consistency", co["consistency"])
    return x.reindex(CO_ORDER).reset_index()


# ---------- 그림 ----------

def fig_platforms(att: pd.DataFrame, b: pd.DataFrame, ext: pd.DataFrame) -> None:
    colors = {"NNEWS": "#2e4057", "BLOG": "#66a182", "BOBAE": "#d1495b", "YOUTUBE": "#edae49"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for ax, co in zip(axes, CO_ORDER):
        g = att[att["company"] == co]
        for pf in PF_ORDER:
            s = g[g["platform"] == pf].sort_values("d_n")
            m = s["v_topic"].rolling(7, min_periods=1).mean()
            if m.max() > 0:
                ax.plot(s["d_n"], m / m.max(), label=f"{PF_KO[pf]} (정점 {m.max():.0f}/일)", color=colors[pf], lw=1.4)
        for d in b.loc[b["company"] == co, "d_n"]:
            ax.axvline(d, color="grey", lw=0.6, ls=":")
        for d in ext.loc[(ext["company"] == co) & ext["d_n"].between(DAYS[0], DAYS[-1]), "d_n"]:
            ax.axvline(d, color="purple", lw=0.6, ls="--", alpha=0.5)
        ax.set_xlim(DAYS[0], DAYS[-1])
        ax.set(title=f"{CO_KO[co]}: 플랫폼별 언급량 (7일 평균 / 자기 정점). 점선 회색 = 발표, 보라 = 외부 사건",
               ylabel="정점 대비")
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("D0 기준 경과일")
    fig.tight_layout()
    fig.savefig(FIG / "b_platform_normalized.png", dpi=150)
    plt.close(fig)


def fig_variants(att: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, co in zip(axes, CO_ORDER):
        g = att[(att["company"] == co) & (att["platform"] == "ALL")].sort_values("d_n")
        for v in ["v_llm", "v_topic", "v_dup", "v_company"]:
            ax.plot(g["d_n"], g[v].rolling(7, min_periods=1).mean(), label=VAR_KO[v], lw=1.2)
        ax.set_yscale("symlog", linthresh=10)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set(title=CO_KO[co], xlabel="D0 기준 경과일", ylabel="7일 평균 글 수 (로그)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "b_variants.png", dpi=150)
    plt.close(fig)


def fig_decay(curves: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, co in zip(axes, CO_ORDER):
        if (co, "ALL") not in curves:
            continue
        t, y, p2, p1 = curves[(co, "ALL")]
        ax.scatter(t, y, s=6, color="grey", label="일별 (정점 = 1)")
        tt = np.linspace(0, t.max(), 300)
        ax.plot(tt, dexp(tt, *p2), color="#d1495b", label=f"이중 지수 (빠른 반감 {np.log(2)/p2[1]:.1f}일, "
                                                          f"느린 {np.log(2)/p2[2]:.0f}일)")
        ax.plot(tt, sexp(tt, *p1), color="#00798c", ls="--", label=f"단일 지수 (반감 {np.log(2)/p1[0]:.1f}일)")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.5)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set(title=f"{CO_KO[co]} 정점 뒤 감쇠 (합계)", xlabel="정점 뒤 일수")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "b_decay.png", dpi=150)
    plt.close(fig)


def main() -> None:
    setup_fonts()
    FIG.mkdir(exist_ok=True)
    docs, daily, b, ext = load_docs(), load_daily(), load_bundles(), load_external()
    att = attention_daily(docs)
    # 공통 daily의 mentions(n_docs)와 v_llm이 같아야 한다
    chk = att.merge(daily[["company", "platform", "d_n", "n_docs"]], on=["company", "platform", "d_n"])
    assert (chk["v_llm"] == chk["n_docs"]).all(), "v_llm이 공통 n_docs와 다르다"

    bz = b1_buzz(att)
    vc = variant_corr(att)
    dec, curves = b3_decay(att)
    h5 = b4_h5(att, daily)
    plc, bb = b5_bundles(att, b)
    sg = b5_surges(att, b, ext, docs)
    prop = b6_proposition(bz)

    save(att, "b_attention_daily")
    save(bz, "b1_buzz")
    save(vc, "b1_variant_corr")
    save(dec, "b3_decay")
    save(h5, "b4_h5")
    save(plc, "b5_placebo_attention")
    save(bb, "b5_bundles_attention")
    save(sg, "b5_surges")
    save(prop, "b6_proposition")
    fig_platforms(att, b, ext)
    fig_variants(att)
    fig_decay(curves)

    tot = att[att["platform"] == "ALL"].groupby("company")[VARIANTS].sum().reindex(CO_ORDER)
    print("\n## 정의별 총량\n" + md(tot.reset_index(), 0))
    print("\n## B1 (ALL)\n" + md(bz[bz["platform"] == "ALL"], 2))
    print("\n## B1 (v_topic 플랫폼별)\n" + md(bz[(bz["variant"] == "v_topic") & (bz["platform"] != "ALL")], 2))
    print("\n## 상관\n" + md(vc))
    print("\n## B3\n" + md(dec, 3))
    print("\n## B4\n" + md(h5, 2))
    print("\n## B5 위약\n" + md(plc))
    print("\n## B5 급등일\n" + md(sg, 2))
    print("\n## B6\n" + md(prop, 3))


if __name__ == "__main__":
    main()
