"""계보 E: 플랫폼 비교 (RQ1. 같은 사고, 같은 발표에 플랫폼마다 여론과 쟁점이 어떻게 다른가).

공통 1차 검정(docs/15의 RQ1)은 발표 묶음의 7일 neg_share 차이를 플랫폼 쌍마다 상관으로 봤고,
상운의 A2는 플랫폼 고정효과를 넣은 패널 회귀를 했다. 여기서는 그 둘이 다루지 않은 것을 본다.

E1 부정 수준: 기업 x 플랫폼 neg_share와 기사, 영상, 본글 단위 군집 부트스트랩 구간.
   정답 표본(플랫폼마다 150건)으로 플랫폼별 LLM 치우침을 재서 보정값을 같이 낸다.
   댓글만 남긴 값도 내서 블로그(본글)와 단위가 다른 점을 드러낸다.
E2 쟁점 구성: 플랫폼별 쟁점 비율을 기업 구성 차이를 걷어 낸 값(세 기업 단순 평균)으로 낸다.
   기업 고정효과 로지스틱 회귀(군집 표준오차)로 플랫폼 차이를 검정한다.
   정답 표본에서 플랫폼별 쟁점 비율을 LLM과 정답으로 나란히 놓아, 플랫폼 차이가 분류기 탓인지 본다.
E3 시점: 플랫폼마다 관심이 언제 몰리는가 (정점, 누적 50% 도달일, 처음 7일 비중)와
   뉴스 댓글 대비 앞서거나 뒤처지는가 (일별 언급량 로그 차분의 교차상관, 시차 -5 ~ +5일).
E4 발표 민감도: 발표 묶음 날의 전후 7일 변화 크기(|Δ neg_share|, |Δ 로그 언급량|)를
   같은 기업, 같은 플랫폼의 ±14일 안 발표 없는 날 변화 크기와 비교한다 (지역 위약).
   "그 플랫폼 여론이 발표 날에 평소보다 크게 움직였는가"를 묻는다. 방향은 묻지 않는다.

실행: python research/gaeun/e_platform.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common_gaeun import (CO_KO, CO_ORDER, FIG, ISSUE_GOLD, ISSUE_KO, ISSUES, MIN_N, PF_KO, PF_ORDER, SEED,
                          cluster_boot, load_bundles, load_daily, load_docs, load_gold, md, plt, save,
                          setup_fonts)

warnings.filterwarnings("ignore", category=FutureWarning)
LAGS = range(-5, 6)


# ---------------------------------------------------------------- E1
def gold_bias(docs: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """정답 표본에서 플랫폼별 LLM 부정 비율 - 정답 부정 비율. neg_share와 같이 '관련 없음'도 분모에 넣는다.
    문항 단위 부트스트랩 구간. dev, test를 모두 쓴다 (치우침 추정이지 분류기 선택이 아니다)."""
    g = gold.merge(docs[["company", "doc_id", "neg"]], on=["company", "doc_id"], how="left")
    g["gneg"] = (g["감성"] == "부정").astype(int)
    g["lneg"] = g["neg"].fillna(0).astype(int)
    rng = np.random.default_rng(SEED)
    rows = []
    for pf in PF_ORDER + ["ALL"]:
        s = g if pf == "ALL" else g[g["platform"] == pf]
        diff = (s["lneg"] - s["gneg"]).to_numpy()
        bs = rng.choice(diff, size=(2000, len(diff))).mean(axis=1)
        rows.append({"platform": pf, "n_gold": len(s), "gold_neg": s["gneg"].mean(), "llm_neg": s["lneg"].mean(),
                     "bias": diff.mean(), "bias_lo": np.percentile(bs, 2.5), "bias_hi": np.percentile(bs, 97.5),
                     "agree": (s["gneg"] == s["lneg"]).mean()})
    return pd.DataFrame(rows)


def e1_level(docs: pd.DataFrame, bias: pd.DataFrame) -> pd.DataFrame:
    lab = docs[docs["label_ok"] == 1]
    bmap = bias.set_index("platform")["bias"].to_dict()
    rows = []
    for co in CO_ORDER + ["ALL"]:
        for pf in PF_ORDER + ["ALL"]:
            s = lab if co == "ALL" else lab[lab["company"] == co]
            s = s if pf == "ALL" else s[s["platform"] == pf]
            if len(s) < MIN_N:
                continue
            est, lo, hi = cluster_boot(s, "neg")
            c = s[s["doc_type"] != "post"]
            cest = cluster_boot(c, "neg")[0] if len(c) >= MIN_N else np.nan
            rows.append({"company": co, "platform": pf, "n_labeled": len(s), "n_units": s["unit_id"].nunique(),
                         "neg_share": est, "lo": lo, "hi": hi, "neg_share_comments": cest,
                         "bias": bmap.get(pf, np.nan), "neg_share_adj": est - bmap.get(pf, np.nan)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E2
def e2_issues(docs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """쟁점 비율 (분모는 분석 대상, 공통 정의와 같다). raw는 전체 비율, std는 세 기업 비율의 단순 평균."""
    a = docs[docs["in_analysis"] == 1]
    rows = []
    for pf in PF_ORDER:
        s = a[a["platform"] == pf]
        r = {"platform": pf, "n": len(s)}
        for i in ISSUES:
            r[f"{i}_raw"] = s[f"issue_{i}"].mean()
            per = [s.loc[s["company"] == co, f"issue_{i}"].mean() for co in CO_ORDER
                   if (s["company"] == co).sum() >= MIN_N]
            r[f"{i}_std"] = float(np.mean(per)) if per else np.nan
        rows.append(r)
    tab = pd.DataFrame(rows)
    # 기업 고정효과 로지스틱 회귀, 기준 플랫폼은 뉴스 댓글. 오즈비와 군집(unit_id) 표준오차 95% 구간.
    tests = []
    a = a.assign(pf=pd.Categorical(a["platform"], PF_ORDER), unit=a["company"] + "|" + a["unit_id"])
    for i in ISSUES:
        m = smf.logit(f"issue_{i} ~ C(pf) + C(company)", data=a).fit(
            disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(a["unit"])[0]})
        for pf in PF_ORDER[1:]:
            k = f"C(pf)[T.{pf}]"
            lo, hi = m.conf_int().loc[k]
            tests.append({"issue": i, "platform": pf, "or_vs_news": np.exp(m.params[k]),
                          "or_lo": np.exp(lo), "or_hi": np.exp(hi), "p": m.pvalues[k]})
    return tab, pd.DataFrame(tests)


def e2_gold(docs: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """정답 표본 안에서 플랫폼별 쟁점 비율: LLM 대 정답. 둘 다 정답이 '관련'인 문항을 분모로 한다."""
    cols = ["company", "doc_id"] + [f"issue_{i}" for i in ISSUES]
    g = gold[gold["관련"] == "관련"].merge(docs[cols], on=["company", "doc_id"], how="left")
    rows = []
    for pf in PF_ORDER:
        s = g[g["platform"] == pf]
        r = {"platform": pf, "n_gold_rel": len(s)}
        for i in ISSUES:
            r[f"{i}_gold"] = (s[ISSUE_GOLD[i]] == "1").mean()
            r[f"{i}_llm"] = s[f"issue_{i}"].fillna(0).mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E3
def e3_timing(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """언급량은 n_labeled(주제 필터 통과, 라벨링한 글)로 센다. 관심은 LLM 관련 판정과 무관하다 (14 문서 B)."""
    rows, cc = [], []
    for co in CO_ORDER:
        piv = (daily[(daily["company"] == co) & daily["platform"].isin(PF_ORDER)]
               .pivot_table(index="d_n", columns="platform", values="n_labeled", aggfunc="sum")
               .reindex(range(-14, 181)).fillna(0))
        for pf in PF_ORDER:
            if pf not in piv:
                continue
            s = piv[pf]
            cum = s.cumsum() / s.sum()
            post = s[s.index >= 0]
            rows.append({"company": co, "platform": pf, "total": int(s.sum()), "peak_dn": int(s.idxmax()),
                         "t50_dn": int(cum[cum >= 0.5].index[0]), "t80_dn": int(cum[cum >= 0.8].index[0]),
                         "share_first7": post.loc[0:6].sum() / s.sum(),
                         "share_after30": post.loc[31:].sum() / s.sum()})
        # 교차상관: D-7 ~ D+60, 로그(1+n) 차분. 시차 +k는 그 플랫폼이 뉴스 댓글보다 k일 뒤에 움직인다는 뜻.
        x = np.log1p(piv.loc[-7:60]).diff().dropna()
        for pf in [p for p in PF_ORDER[1:] if p in x]:
            for lag in LAGS:
                r = x["NNEWS"].corr(x[pf].shift(-lag))
                cc.append({"company": co, "platform": pf, "lag": lag, "r": r})
    return pd.DataFrame(rows), pd.DataFrame(cc)


# ---------------------------------------------------------------- E4
def all_day_deltas(daily: pd.DataFrame, k: int = 7) -> pd.DataFrame:
    """기업 x 플랫폼마다 모든 날의 전후 k일 차이 (공통 스크립트와 같은 정의)."""
    out = []
    for (co, pf), day in daily[daily["platform"].isin(PF_ORDER)].groupby(["company", "platform"]):
        s = day.set_index("d_n")[["n_labeled", "n_neg"]].reindex(range(-14, 181)).fillna(0)
        pre = s.rolling(k).sum().shift(1)
        post = s.iloc[::-1].rolling(k).sum().iloc[::-1]
        ok = (pre["n_labeled"] >= MIN_N) & (post["n_labeled"] >= MIN_N)
        dneg = (post["n_neg"] / post["n_labeled"] - pre["n_neg"] / pre["n_labeled"]).where(ok)
        dlog = np.log((post["n_labeled"] / k + 1) / (pre["n_labeled"] / k + 1)).where(ok)
        out.append(pd.DataFrame({"company": co, "platform": pf, "d_n": s.index,
                                 "abs_d_neg": dneg.abs().to_numpy(), "abs_d_log": dlog.abs().to_numpy(),
                                 "d_neg": dneg.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def e4_sensitivity(dd: pd.DataFrame, bundles: pd.DataFrame, radius: int = 14, reps: int = 10000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    bdays = bundles.groupby("company")["d_n"].apply(set).to_dict()
    rows = []
    for pf in PF_ORDER:
        for metric in ["abs_d_neg", "abs_d_log"]:
            obs, pools = [], []
            for _, b in bundles.iterrows():
                cell = dd[(dd["company"] == b["company"]) & (dd["platform"] == pf)]
                v = cell.loc[cell["d_n"] == b["d_n"], metric]
                if v.empty or np.isnan(v.iloc[0]):
                    continue
                pool = cell[((cell["d_n"] - b["d_n"]).abs() <= radius) & ~cell["d_n"].isin(bdays[b["company"]])
                            & cell[metric].notna()][metric].to_numpy()
                if len(pool):
                    obs.append(v.iloc[0])
                    pools.append(pool)
            if not obs:
                continue
            draws = np.column_stack([rng.choice(p, reps) for p in pools]).mean(axis=1)
            o = float(np.mean(obs))
            rows.append({"platform": pf, "metric": metric, "n_bundles": len(obs), "obs_mean": o,
                         "placebo_mean": draws.mean(), "ratio": o / draws.mean(),
                         "placebo_lo": np.percentile(draws, 2.5), "placebo_hi": np.percentile(draws, 97.5),
                         "p_higher": float((draws >= o).mean()), "p_lower": float((draws <= o).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 그림
def figures(lv: pd.DataFrame, std: pd.DataFrame, tm: pd.DataFrame, daily: pd.DataFrame) -> None:
    setup_fonts()
    FIG.mkdir(exist_ok=True)
    colors = {"NNEWS": "#4C72B0", "BOBAE": "#DD8452", "YOUTUBE": "#C44E52", "BLOG": "#55A868"}
    # 1. 기업 x 플랫폼 neg_share와 구간, 보정값
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.2
    for j, pf in enumerate(PF_ORDER):
        s = lv[(lv["platform"] == pf)].set_index("company").reindex(CO_ORDER)
        x = np.arange(3) + (j - 1.5) * w
        ax.bar(x, s["neg_share"], w, color=colors[pf], label=PF_KO[pf],
               yerr=[s["neg_share"] - s["lo"], s["hi"] - s["neg_share"]], capsize=2)
        ax.scatter(x, s["neg_share_adj"], marker="_", s=120, color="black", zorder=3)
    ax.set_xticks(range(3), [CO_KO[c] for c in CO_ORDER])
    ax.set_ylabel("neg_share")
    ax.set_title("플랫폼별 부정 비율 (막대: LLM, 가로선: 정답 표본 치우침 보정)")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    ax.set_ylim(0, 0.85)
    fig.tight_layout()
    fig.savefig(FIG / "e1_neg_share.png", dpi=150)
    plt.close(fig)
    # 2. 쟁점 구성 (기업 구성 보정) 히트맵
    m = std.set_index("platform")[[f"{i}_std" for i in ISSUES]]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=0.45)
    ax.set_xticks(range(len(ISSUES)), [ISSUE_KO[i] for i in ISSUES], fontsize=9)
    ax.set_yticks(range(len(m)), [PF_KO[p] for p in m.index])
    for (r, c), v in np.ndenumerate(m.to_numpy()):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.3 else "black")
    ax.set_title("플랫폼별 쟁점 비율 (세 기업 단순 평균)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIG / "e2_issues.png", dpi=150)
    plt.close(fig)
    # 3. 누적 관심 곡선
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, co in zip(axes, CO_ORDER):
        piv = (daily[(daily["company"] == co) & daily["platform"].isin(PF_ORDER)]
               .pivot_table(index="d_n", columns="platform", values="n_labeled", aggfunc="sum")
               .reindex(range(-14, 181)).fillna(0))
        for pf in PF_ORDER:
            if pf in piv and piv[pf].sum() > 0:
                ax.plot(piv.index, piv[pf].cumsum() / piv[pf].sum(), color=colors[pf], label=PF_KO[pf])
        ax.axhline(0.5, color="grey", lw=0.6, ls=":")
        ax.set_xlim(-14, 120)
        ax.set_title(CO_KO[co])
        ax.set_xlabel("D+n")
    axes[0].set_ylabel("누적 언급량 비중")
    axes[0].legend(fontsize=8)
    fig.suptitle("플랫폼별 누적 관심 (주제 필터 통과 글)")
    fig.tight_layout()
    fig.savefig(FIG / "e3_cumulative.png", dpi=150)
    plt.close(fig)


def main() -> None:
    docs, daily, bundles, gold = load_docs(), load_daily(), load_bundles(), load_gold()
    bias = gold_bias(docs, gold)
    save(bias, "e1_gold_bias")
    print(md(bias))
    lv = e1_level(docs, bias)
    save(lv, "e1_level")
    print(md(lv))
    tab, tests = e2_issues(docs)
    save(tab, "e2_issues_platform")
    save(tests, "e2_issues_logit")
    print(md(tab))
    print(md(tests))
    gi = e2_gold(docs, gold)
    save(gi, "e2_issues_gold_check")
    print(md(gi))
    tm, cc = e3_timing(daily)
    save(tm, "e3_timing")
    save(cc, "e3_xcorr")
    print(md(tm))
    best = cc.loc[cc.groupby(["company", "platform"])["r"].idxmax()]
    print(md(best))
    print(md(cc.pivot_table(index=["company", "platform"], columns="lag", values="r").reset_index(), 2))
    dd = all_day_deltas(daily)
    sens = e4_sensitivity(dd, bundles)
    save(sens, "e4_sensitivity")
    print(md(sens))
    figures(lv, tab, tm, daily)


if __name__ == "__main__":
    main()
