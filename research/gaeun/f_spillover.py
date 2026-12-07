"""계보 F: 전이와 연쇄 (RQ3. 뒤에 터진 사고가 앞선 기업 여론을 다시 건드리고, 비난 대상이 업계와 정부로 옮겨 가나).

공통 1차 검정(docs/15의 RQ3)은 쿠팡 D0 전후 7일의 앞선 기업 언급량, 부정 비율, 외부 비난을 비교했다.
여기서는 세 가지를 더한다.

분석 대상 in_analysis_F = in_analysis 1 이거나, topic_flag가 "다른기업"이고 구간 안이며 중복이 아닌 글.
  "다른기업" 글은 제목에 그 기업 이름이 없고 다른 대상 기업 이름만 있어 주제 필터가 뺀 글이다
  (예: KT 검색에 걸린 쿠팡 유출 기사의 댓글). 전이 분석에서는 이 글이 핵심이라 되살린다 (14 문서 F).
  이 글들은 LLM 라벨이 없으므로 언급량에만 쓰고, 감성과 쟁점에는 쓰지 않는다.

F1 관심 전이: 쿠팡 D0(KT 기준 D+75, 롯데카드 기준 D+80) 전후 7일, 14일 앞선 기업 언급량의 로그 비를
   같은 기업 D+30 ~ D+170의 다른 날(쿠팡 D0 ±7일 제외) 로그 비 분포와 비교한다 (위약).
   언급량을 '쿠팡을 함께 말하는 글'과 '아닌 글'로 나눠 늘어난 몫이 어디서 왔는지 본다.
   반대 방향(쿠팡 글 안에서 KT, 롯데카드, SKT를 언급하는 비율)도 시기별로 센다.
F2 전이 글의 내용: 쿠팡 D0 뒤 30일 동안 앞선 기업 글 중 쿠팡을 함께 말하는 글과 아닌 글의
   neg_share, 쟁점, 비난 대상 사전(정부, 업계, 연쇄 표현) 비율 차이 (기사, 영상 단위 군집 부트스트랩).
F3 연쇄 틀: 세 기업 전체에서 다른 유출 기업(SKT 또는 다른 대상 기업)을 함께 말하는 글은
   정부, 업계 비난과 연쇄 표현이 더 많은가 (기업, 플랫폼 고정효과 로지스틱, 군집 표준오차).
F4 비난 대상의 시기 변화: 기업마다 시기별 정부, 업계, 연쇄 표현, 외부 비난, 다른 유출 기업 언급 비율.

비난 대상 사전은 common_gaeun.DICTS. 결과를 보기 전에 고정했고, --check로 사전마다 무작위 30건을 뽑아
정밀도를 손으로 확인했다 (결과는 연구 노트). 확인용 원문 파일은 임시 폴더에만 쓰고 올리지 않는다.

실행: python research/gaeun/f_spillover.py [--check 출력폴더]
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common_gaeun import (CO_KO, CO_ORDER, DATA, DICTS, ENC, FIG, ISSUES, SEED, cluster_boot,
                          cluster_boot_diff, d0, load_docs, load_texts, md, plt, save,
                          setup_fonts)

warnings.filterwarnings("ignore", category=FutureWarning)
EARLY = ["KT", "LOTTECARD"]
KW = list(DICTS)
KW_KO = {"kw_gov": "정부, 국회 언급", "kw_industry": "업계 언급", "kw_serial": "연쇄 표현",
         "kw_industry2": "업계 언급(수정)", "kw_serial2": "연쇄 표현(수정)"}
PHASES = [(-14, -1, "D-14~-1"), (0, 7, "D0~7"), (8, 30, "D8~30"), (31, 74, "D31~74"),
          (75, 120, "D75~120"), (121, 180, "D121~180")]


def cp_dn(co: str) -> int:
    """쿠팡 D0가 이 기업 기준 며칠째인가."""
    return (pd.Timestamp(d0("COUPANG")) - pd.Timestamp(d0(co))).days


def prepare(docs: pd.DataFrame) -> pd.DataFrame:
    d = docs.copy()
    d["spill_row"] = ((d["topic_flag"] == "다른기업") & (d["in_window"] == "1") & (d["dup_of"] == "")).astype(int)
    d["in_analysis_F"] = ((d["in_analysis"] == 1) | (d["spill_row"] == 1)).astype(int)
    d["co_cp"] = d["co_mention"].str.contains("COUPANG").astype(int)
    others = {"KT": ["LOTTECARD", "COUPANG"], "LOTTECARD": ["KT", "COUPANG"], "COUPANG": ["KT", "LOTTECARD"]}
    d["co_any"] = 0
    for co, oth in others.items():
        m = d["company"] == co
        d.loc[m, "co_any"] = d.loc[m, "co_mention"].str.contains("|".join(oth)).astype(int)
    d["other_breach"] = ((d["co_any"] == 1) | (d["mentions_skt"] == 1)).astype(int)
    d["unit"] = d["company"] + "|" + d["unit_id"]
    return d


def nb(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """사전 지표(kw_*)는 블로그를 뺀다. 긴 글에서 다른 뜻으로 걸리는 경우가 많았다 (정밀도 확인, 연구 노트)."""
    return df[df["platform"] != "BLOG"] if metric.startswith("kw_") else df


def phase_of(dn: pd.Series) -> pd.Series:
    out = pd.Series("", index=dn.index)
    for lo, hi, name in PHASES:
        out[(dn >= lo) & (dn <= hi)] = name
    return out


# ---------------------------------------------------------------- F1
def daily_counts(d: pd.DataFrame, co: str) -> pd.DataFrame:
    s = d[(d["company"] == co) & (d["in_analysis_F"] == 1)]
    g = pd.DataFrame({
        "all": s.groupby("d_n").size(),
        "own": s[s["spill_row"] == 0].groupby("d_n").size(),
        "spill_rows": s[s["spill_row"] == 1].groupby("d_n").size(),
        "with_cp": s[(s["co_cp"] == 1) | (s["spill_row"] == 1)].groupby("d_n").size(),
    }).reindex(range(-14, 181)).fillna(0)
    g["without_cp"] = g["all"] - g["with_cp"]
    return g


def log_ratio(s: pd.Series, day: int, k: int) -> float:
    pre = s.loc[day - k:day - 1].mean()
    post = s.loc[day:day + k - 1].mean()
    return float(np.log((post + 1) / (pre + 1)))


def f1_attention(d: pd.DataFrame, ext: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, decomp = [], []
    for co in EARLY:
        g = daily_counts(d, co)
        c = cp_dn(co)
        for k in (7, 14):
            for col in ["all", "own", "without_cp", "with_cp"]:
                obs = log_ratio(g[col], c, k)
                cand = [x for x in range(30 + k, 181 - k) if abs(x - c) > 7]
                plac = np.array([log_ratio(g[col], x, k) for x in cand])
                rows.append({"company": co, "cp_dn": c, "k": k, "series": col,
                             "pre_mean": g[col].loc[c - k:c - 1].mean(), "post_mean": g[col].loc[c:c + k - 1].mean(),
                             "log_ratio": obs, "placebo_mean": plac.mean(), "placebo_p95": np.percentile(plac, 95),
                             "rank_p": float((plac >= obs).mean()), "n_placebo": len(plac)})
        # 늘어난 몫의 출처 (14일)
        pre, post = g.loc[c - 14:c - 1].sum(), g.loc[c:c + 13].sum()
        decomp.append({"company": co, "pre14_all": pre["all"], "post14_all": post["all"],
                       "post14_with_cp": post["with_cp"], "post14_spill_rows": post["spill_rows"],
                       "increase": post["all"] - pre["all"],
                       "share_of_increase_with_cp": (post["with_cp"] - pre["with_cp"]) / (post["all"] - pre["all"])
                       if post["all"] != pre["all"] else np.nan})
    # 쿠팡 D0 ±7일 안의 다른 사건 (겹침 표시)
    near = []
    for co in EARLY:
        c = cp_dn(co)
        x = ext[ext["company"].isin([co, "ALL", "COUPANG"])].copy()
        x["dn_" + co] = (pd.to_datetime(x["date"]) - pd.Timestamp(d0(co))).dt.days
        x = x[(x["dn_" + co] - c).abs() <= 14]
        for _, r in x.iterrows():
            near.append({"company": co, "date": r["date"], "ext_company": r["company"], "type": r["type"],
                         "title": r["title"], "d_n": r["dn_" + co], "from_cp_d0": r["dn_" + co] - c})
    return pd.DataFrame(rows), pd.DataFrame(decomp), pd.DataFrame(near)


def f1_reverse(d: pd.DataFrame) -> pd.DataFrame:
    """각 기업 분석 대상 글 중 다른 대상 기업, SKT를 언급하는 비율 (시기별)."""
    a = d[d["in_analysis"] == 1].copy()
    a["phase"] = phase_of(a["d_n"])
    rows = []
    for co in CO_ORDER:
        s = a[a["company"] == co]
        for ph, t in s.groupby("phase", sort=False):
            r = {"company": co, "phase": ph, "n": len(t), "skt": t["mentions_skt"].mean()}
            for oth in CO_ORDER:
                if oth != co:
                    r[f"mentions_{oth}"] = t["co_mention"].str.contains(oth).mean()
            rows.append(r)
    out = pd.DataFrame(rows)
    order = {p[2]: i for i, p in enumerate(PHASES)}
    return out.sort_values(["company", "phase"], key=lambda c: c.map(order) if c.name == "phase" else c)


# ---------------------------------------------------------------- F2
def f2_content(d: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    rows = []
    for co in EARLY:
        c = cp_dn(co)
        lab = d[(d["company"] == co) & (d["label_ok"] == 1)]
        post = lab[(lab["d_n"] >= c) & (lab["d_n"] < c + days)]
        pre = lab[(lab["d_n"] >= c - days) & (lab["d_n"] < c)]
        groups = {"쿠팡 함께 언급(후)": post[post["co_cp"] == 1], "쿠팡 언급 없음(후)": post[post["co_cp"] == 0],
                  "전 30일 전체": pre}
        for metric, base in [("neg", "label_ok")] + [(f"issue_{i}", "in_analysis") for i in ISSUES] + \
                            [(k, "in_analysis") for k in KW]:
            r = {"company": co, "metric": metric}
            gs = {k: nb(v if base == "label_ok" else v[v["in_analysis"] == 1], metric) for k, v in groups.items()}
            for k, v in gs.items():
                r[f"{k}_n"] = len(v)
                r[k] = v[metric].mean() if len(v) else np.nan
            est, lo, hi = cluster_boot_diff(gs["쿠팡 함께 언급(후)"], gs["쿠팡 언급 없음(후)"], metric, cluster="unit")
            r.update({"diff_with_vs_without": est, "lo": lo, "hi": hi})
            est, lo, hi = cluster_boot_diff(gs["쿠팡 언급 없음(후)"], gs["전 30일 전체"], metric, cluster="unit")
            r.update({"diff_without_vs_pre": est, "lo2": lo, "hi2": hi})
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- F3
def f3_frame(d: pd.DataFrame) -> pd.DataFrame:
    a = d[d["in_analysis"] == 1].copy()
    lab = d[d["label_ok"] == 1].copy()
    rows = []
    for metric, data in [("neg", lab), ("issue_external", a), ("issue_blame", a), ("issue_churn", a)] + \
                        [(k, a) for k in KW]:
        data = nb(data, metric)
        for x in ["other_breach", "mentions_skt", "co_any"]:
            m = smf.logit(f"{metric} ~ {x} + C(company) + C(platform)", data=data).fit(
                disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(data["unit"])[0]})
            lo, hi = m.conf_int().loc[x]
            rows.append({"metric": metric, "exposure": x, "n_exposed": int(data[x].sum()), "n": len(data),
                         "rate_exposed": data.loc[data[x] == 1, metric].mean(),
                         "rate_not": data.loc[data[x] == 0, metric].mean(),
                         "or": np.exp(m.params[x]), "or_lo": np.exp(lo), "or_hi": np.exp(hi), "p": m.pvalues[x]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- F4
def f4_phase(d: pd.DataFrame) -> pd.DataFrame:
    a = d[d["in_analysis"] == 1].copy()
    a["phase"] = phase_of(a["d_n"])
    rows = []
    for co in CO_ORDER:
        for lo_, hi_, ph in PHASES:
            t = a[(a["company"] == co) & (a["phase"] == ph)]
            if len(t) < 30:
                continue
            r = {"company": co, "phase": ph, "n": len(t)}
            for m in KW + ["issue_external", "issue_blame", "other_breach"]:
                est, lo, hi = cluster_boot(nb(t, m), m, cluster="unit", reps=1000)
                r[m], r[f"{m}_lo"], r[f"{m}_hi"] = est, lo, hi
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 그림
def figures(d: pd.DataFrame, ph: pd.DataFrame) -> None:
    setup_fonts()
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for ax, co in zip(axes, EARLY):
        g = daily_counts(d, co)
        c = cp_dn(co)
        r = g.loc[30:180].rolling(7, min_periods=1).mean()
        ax.fill_between(r.index, 0, r["without_cp"], color="#4C72B0", alpha=0.6, label="쿠팡 언급 없음")
        ax.fill_between(r.index, r["without_cp"], r["all"], color="#C44E52", alpha=0.7,
                        label="쿠팡 함께 언급 (다른기업 글 포함)")
        ax.axvline(c, color="black", ls="--", lw=0.8)
        ax.axvline(c + 9, color="black", ls=":", lw=0.8)
        ax.text(c + 1, ax.get_ylim()[1] * 0.55, "쿠팡 D0", fontsize=8)
        ax.text(c + 10, ax.get_ylim()[1] * 0.45, "유출 확대", fontsize=8)
        ax.set_title(f"{CO_KO[co]} 언급량 (7일 평균, D+30 이후)")
        ax.set_xlabel("D+n (그 기업 기준)")
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "f1_spillover_volume.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    names = {**KW_KO, "issue_external": "외부 비난(LLM)", "other_breach": "다른 유출 기업 언급"}
    colors = {"kw_gov": "#4C72B0", "kw_industry2": "#55A868", "kw_serial2": "#C44E52",
              "issue_external": "#8172B2", "other_breach": "#937860"}
    for ax, co in zip(axes, CO_ORDER):
        t = ph[ph["company"] == co]
        x = np.arange(len(t))
        for m in ["kw_gov", "kw_industry2", "kw_serial2", "issue_external", "other_breach"]:
            ax.errorbar(x, t[m], yerr=[t[m] - t[f"{m}_lo"], t[f"{m}_hi"] - t[m]], marker="o", ms=3,
                        capsize=2, color=colors[m], label=names[m])
        ax.set_xticks(x, t["phase"], rotation=30, fontsize=8)
        ax.set_title(CO_KO[co])
        if co in EARLY:
            i = list(t["phase"]).index("D75~120") if "D75~120" in list(t["phase"]) else None
            if i is not None:
                ax.axvspan(i - 0.5, i + 0.5, color="grey", alpha=0.15)
    axes[0].set_ylabel("분석 대상 글 중 비율")
    axes[0].legend(fontsize=7)
    fig.suptitle("시기별 정부·업계 언급과 연쇄 표현 (사전 지표는 블로그 제외, 회색: 쿠팡 사고 이후 구간)")
    fig.tight_layout()
    fig.savefig(FIG / "f4_blame_targets.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 사전 확인
def check_dict(d: pd.DataFrame, outdir: Path, n: int = 30) -> None:
    """사전마다 분석 대상에서 무작위 n건을 뽑아 원문과 함께 쓴다. 사람이 읽고 맞음/틀림을 센다."""
    outdir.mkdir(parents=True, exist_ok=True)
    a = d[d["in_analysis"] == 1]
    for k in KW:
        s = a[a[k] == 1].sample(n, random_state=SEED)[["company", "doc_id", "platform"]]
        t = load_texts(s)
        body = (t["title"] + " | " + t["text"]).str.replace(r"\s+", " ", regex=True)

        def around(x: str, pat: str = DICTS[k]) -> str:
            m = re.search(pat, x)  # 걸린 말 앞뒤 100자를 보여 준다
            return x[:200] if m is None else "…" + x[max(0, m.start() - 100):m.end() + 100] + "…"
        t["text"] = body.map(around)
        t[["company", "platform", "text"]].to_csv(outdir / f"check_{k}.csv", index=False, encoding=ENC)
        print("확인용:", outdir / f"check_{k}.csv")


def main() -> None:
    d = prepare(load_docs())
    if "--check" in sys.argv:
        check_dict(d, Path(sys.argv[sys.argv.index("--check") + 1]))
        return
    ext = pd.read_csv(DATA / "events" / "external_events.csv", encoding=ENC)
    print("in_analysis_F:", int(d["in_analysis_F"].sum()), "되살린 다른기업 글:", int(d["spill_row"].sum()))
    att, dec, near = f1_attention(d, ext)
    save(att, "f1_attention")
    save(dec, "f1_decomposition")
    save(near, "f1_overlap_events")
    print(md(att))
    print(md(dec))
    print(md(near))
    rev = f1_reverse(d)
    save(rev, "f1_reverse_mentions")
    print(md(rev))
    ct = f2_content(d)
    save(ct, "f2_content")
    print(md(ct))
    fr = f3_frame(d)
    save(fr, "f3_frame")
    print(md(fr))
    ph = f4_phase(d)
    save(ph, "f4_phase")
    print(md(ph[["company", "phase", "n"] + KW + ["issue_external", "issue_blame", "other_breach"]]))
    figures(d, ph)


if __name__ == "__main__":
    main()
