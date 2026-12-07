"""01_research_design.md의 가설(H1 ~ H5), 기업 비교 명제, 탐색 질문(RQ1 ~ RQ3)을 한 번에 검정한다.

입력: DATA/analysis/daily.csv, DATA/processed/docs_labeled.csv, DATA/events/(문장 코딩 final, 전략 점수, 외부 사건),
      DATA/analysis/company_summary.csv. 먼저 scripts/aggregate.py를 돌려 둔다.
출력: DATA/analysis/hypotheses/*.csv, docs/15_hypothesis_results.md(집계값만), docs/figures/timeline_*.png

설계
- 발표 묶음(bundle): 같은 기업, 같은 날(d_n) 발표는 하나로 묶는다. 전략 표시는 OR, 점수는 평균.
- 발표 유형 (문장 코딩 final 기준)
  - 재건 중심: rebuild 점수가 deny + diminish보다 크다. 방어 중심: deny + diminish + 피해자 강조 비율이 rebuild 이상.
  - 사과만: 사과 문장은 있고 보상, 재발 방지 문장은 없다. 사과+보상+시정: 셋 다 있다.
- 지표: 전 7일 [e-7, e-1]과 후 7일 [e, e+6]. 플랫폼 합계(ALL). 부정 비율은 neg_share(부정 / 라벨링한 글).
- 묶음 하나의 전후 차이는 두 비율 z검정. 유형별로는 묶음들의 차이 평균, 부트스트랩 95% 신뢰구간(묶음 재표집 5,000회),
  Wilcoxon 부호순위 검정, 감소한 묶음 수를 낸다. 3일, 14일 차이도 같이 낸다.
- 단절 시계열(ITS): 묶음마다 전후 14일 일별 neg_share = 추세 + 발표 뒤 수준 변화 + 기울기 변화 + 요일, 글 수 가중 최소제곱, HAC 표준오차.
- 사건이 3건이고 발표가 몰려 있어 인과가 아니라 관련성으로 해석한다. 검정을 여러 번 하므로 p값은 참고로만 쓴다.

    python scripts/test_hypotheses.py
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, ROOT, d0  # noqa: E402
from scripts.aggregate import event_file  # noqa: E402

OUT = DATA / "analysis" / "hypotheses"
DOC = ROOT / "docs" / "15_hypothesis_results.md"
FIG = ROOT / "docs" / "figures"
EV = DATA / "events"
CO_KO = {"KT": "KT", "LOTTECARD": "롯데카드", "COUPANG": "쿠팡"}
CO_ORDER = ["KT", "LOTTECARD", "COUPANG"]
PF_KO = {"NNEWS": "뉴스 댓글", "BLOG": "블로그", "BOBAE": "보배드림", "YOUTUBE": "유튜브", "ALL": "합계"}
SCALE = {"KT": "2만 2,227명", "LOTTECARD": "297만 명", "COUPANG": "3,370만 계정"}  # events/incidents.csv
DENY = ["attack_accuser", "denial", "scapegoat"]
DIMINISH = ["excuse", "justification"]
BOLSTER = ["reminder", "ingratiation", "victimage"]
STRAT_COLS = DENY + DIMINISH + ["compensation", "apology"] + BOLSTER
COUNTS = ["n_labeled", "n_docs", "n_neg", "n_anger", "n_fear", "n_issue_blame", "n_issue_comp", "n_issue_apology",
          "n_issue_external"]
RNG = np.random.default_rng(20261207)
MIN_N = 30  # 전후 각 구간의 라벨링 글이 이보다 적으면 그 묶음의 차이는 빈칸 (D0 발표는 사고 전 글이 거의 없다)
MIN_BUNDLES = 5  # 묶음이 이보다 적으면 판정하지 않는다
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


# ---------- 발표 묶음 ----------

def event_flags() -> pd.DataFrame:
    """문장 코딩 final로 발표마다 전략 표시와 비율을 만든다."""
    s = pd.read_csv(EV / "response_sentences.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    s = s[s["coder"] == "final"].copy()
    cols = STRAT_COLS + ["corrective"]
    s[cols] = s[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    s["is_strategy"] = (s[STRAT_COLS].sum(axis=1) > 0).astype(int)
    g = s.groupby("event_id")[cols + ["is_strategy"]].sum()
    n = g["is_strategy"].replace(0, np.nan)
    return pd.DataFrame({
        "has_apology": (g["apology"] > 0).astype(int), "has_comp": (g["compensation"] > 0).astype(int),
        "has_corrective": (g["corrective"] > 0).astype(int),
        "victimage_share": (g["victimage"] / n).fillna(0),
    })


def make_bundles() -> pd.DataFrame:
    """발표를 같은 기업, 같은 날로 묶는다."""
    ev = pd.read_csv(event_file("response_scores_summary_final.csv"), encoding="utf-8-sig")
    ev = ev.join(event_flags(), on="event_id")
    ev["d_n"] = ev["d_n"].astype(int)
    agg = ev.groupby(["company", "d_n"]).agg(
        events=("event_id", " ".join), n_events=("event_id", "size"), speaker=("speaker", " ".join),
        deny=("deny", "mean"), diminish=("diminish", "mean"), rebuild=("rebuild", "mean"),
        corrective=("corrective", "mean"), victimage_share=("victimage_share", "mean"),
        has_apology=("has_apology", "max"), has_comp=("has_comp", "max"), has_corrective=("has_corrective", "max"),
    ).reset_index()
    defense = agg["deny"].fillna(0) + agg["diminish"].fillna(0) + agg["victimage_share"]
    scored = agg["rebuild"].notna()
    agg["type_center"] = np.select(
        [~scored, agg["rebuild"] > agg["deny"] + agg["diminish"], defense >= agg["rebuild"]],
        ["점수 없음", "재건 중심", "방어 중심"], "혼합")
    agg["type_combo"] = np.select(
        [(agg["has_apology"] == 1) & (agg["has_comp"] == 0) & (agg["has_corrective"] == 0),
         (agg["has_apology"] == 1) & (agg["has_comp"] == 1) & (agg["has_corrective"] == 1),
         agg["has_apology"] == 1],
        ["사과만", "사과+보상+시정", "사과+일부"], "사과 없음")
    agg["bundle_id"] = agg["company"] + "-D" + agg["d_n"].astype(str)
    return agg


def window(day: pd.DataFrame, lo: int, hi: int) -> pd.Series:
    """일별 합계(ALL)에서 [lo, hi] 구간 합과 일수."""
    w = day[(day["d_n"] >= lo) & (day["d_n"] <= hi)]
    s = w[COUNTS].sum()
    s["days"] = len(w)
    return s


def ratios(s: pd.Series) -> dict:
    """구간 합으로 비율 지표를 만든다."""
    def div(a: float, b: float) -> float:
        return a / b if b else np.nan
    return {"neg_share": div(s["n_neg"], s["n_labeled"]), "neg_ratio": div(s["n_neg"], s["n_docs"]),
            "anger": div(s["n_anger"], s["n_neg"]), "blame": div(s["n_issue_blame"], s["n_docs"]),
            "comp": div(s["n_issue_comp"], s["n_docs"]), "apology_issue": div(s["n_issue_apology"], s["n_docs"]),
            "mentions": div(s["n_labeled"], s["days"])}


def two_prop(x1: float, n1: float, x2: float, n2: float) -> float:
    """두 비율 z검정 p값 (양측)."""
    if min(n1, n2) == 0:
        return np.nan
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return float(2 * stats.norm.sf(abs((x2 / n2 - x1 / n1) / se))) if se else np.nan


def bundle_windows(bundles: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """묶음마다 전후 3, 7, 14일 지표와 차이, 7일 neg_share 두 비율 검정."""
    rows = []
    for _, b in bundles.iterrows():
        day = daily[(daily["company"] == b["company"]) & (daily["platform"] == "ALL")]
        row = b.to_dict()
        for k in (3, 7, 14):
            pre, post = window(day, b["d_n"] - k, b["d_n"] - 1), window(day, b["d_n"], b["d_n"] + k - 1)
            rp, rq = ratios(pre), ratios(post)
            if k == 7:
                row.update({"n_pre7": int(pre["n_labeled"]), "n_post7": int(post["n_labeled"])})
                row.update({f"pre7_{m}": v for m, v in rp.items()})
                row.update({f"post7_{m}": v for m, v in rq.items()})
                row["p7_neg_share"] = two_prop(pre["n_neg"], pre["n_labeled"], post["n_neg"], post["n_labeled"])
                row["p7_anger"] = two_prop(pre["n_anger"], pre["n_neg"], post["n_anger"], post["n_neg"])
            ok = min(pre["n_labeled"], post["n_labeled"]) >= MIN_N
            for m in rp:
                row[f"d{k}_{m}"] = rq[m] - rp[m] if ok else np.nan
            row[f"d{k}_log_mentions"] = np.log((rq["mentions"] + 1) / (rp["mentions"] + 1)) if ok else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- 검정 ----------

def boot_ci(x: np.ndarray, n: int = 5000) -> tuple[float, float]:
    """평균의 부트스트랩 95% 신뢰구간."""
    if len(x) < 2:
        return (np.nan, np.nan)
    m = RNG.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def group_test(bw: pd.DataFrame, mask: pd.Series, metric: str, label: str, expect: str) -> dict:
    """묶음 집합의 차이(metric) 평균, 신뢰구간, Wilcoxon, 감소 수. expect는 기대 방향(-, +)."""
    x = bw.loc[mask, metric].dropna().to_numpy()
    lo, hi = boot_ci(x)
    p = stats.wilcoxon(x).pvalue if len(x) >= 5 and np.any(x != 0) else np.nan
    up = int((x > 0).sum())
    sign_ok = (np.mean(x) < 0) if expect == "-" else (np.mean(x) > 0)
    return {"test": label, "metric": metric, "n": len(x), "mean": np.mean(x) if len(x) else np.nan,
            "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p, "n_up": up, "n_down": len(x) - up,
            "expected": expect, "direction_ok": bool(sign_ok) if len(x) else None,
            "ci_excludes_0": bool(len(x) >= 2 and (hi < 0 or lo > 0))}


def diff_test(bw: pd.DataFrame, a: pd.Series, b: pd.Series, metric: str, label: str) -> dict:
    """두 묶음 집합의 차이 비교 (a - b). Mann-Whitney와 평균 차 부트스트랩."""
    x, y = bw.loc[a, metric].dropna().to_numpy(), bw.loc[b, metric].dropna().to_numpy()
    if len(x) < 1 or len(y) < 1:
        return {"test": label, "metric": metric, "n": f"{len(x)} vs {len(y)}"}
    d = RNG.choice(x, (5000, len(x))).mean(1) - RNG.choice(y, (5000, len(y))).mean(1)
    p = stats.mannwhitneyu(x, y).pvalue if len(x) >= 2 and len(y) >= 2 else np.nan
    return {"test": label, "metric": metric, "n": f"{len(x)} vs {len(y)}", "mean": x.mean() - y.mean(),
            "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5)), "mannwhitney_p": p}


def its(bundles: pd.DataFrame, daily: pd.DataFrame, k: int = 14) -> pd.DataFrame:
    """묶음마다 전후 k일 단절 시계열. level은 발표 직후 neg_share 수준 변화."""
    rows = []
    for _, b in bundles.iterrows():
        day = daily[(daily["company"] == b["company"]) & (daily["platform"] == "ALL")]
        w = day[(day["d_n"] >= b["d_n"] - k) & (day["d_n"] <= b["d_n"] + k - 1) & (day["n_labeled"] > 0)].copy()
        if len(w) < 2 * k * 0.7 or (w["d_n"] < b["d_n"]).sum() < 5:
            continue
        w["t"] = w["d_n"] - b["d_n"]
        w["post"] = (w["t"] >= 0).astype(int)
        w["t_post"] = w["t"] * w["post"]
        dow = pd.get_dummies(pd.to_datetime(w["date"]).dt.day_of_week, prefix="dow", drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([w[["t", "post", "t_post"]].astype(float), dow], axis=1))
        y = w["n_neg"] / w["n_labeled"]
        fit = sm.WLS(y, X, weights=w["n_labeled"]).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        rows.append({"bundle_id": b["bundle_id"], "type_center": b["type_center"], "type_combo": b["type_combo"],
                     "days": len(w), "level": fit.params["post"], "level_p": fit.pvalues["post"],
                     "slope_change": fit.params["t_post"], "slope_p": fit.pvalues["t_post"]})
    return pd.DataFrame(rows)


def run_hypotheses(bw: pd.DataFrame) -> pd.DataFrame:
    """H1 ~ H4."""
    rebuild = bw["type_center"] == "재건 중심"
    defense = bw["type_center"] == "방어 중심"
    apol_only = bw["type_combo"] == "사과만"
    full = bw["type_combo"] == "사과+보상+시정"
    comp = bw["has_comp"] == 1
    rows = []
    for k in (7, 3, 14):
        rows.append(group_test(bw, rebuild, f"d{k}_neg_share", f"H1 재건 중심 발표 뒤 부정 감소 ({k}일)", "-"))
    rows.append(group_test(bw, rebuild, "d7_neg_ratio", "H1 재건 중심 (neg_ratio 기준)", "-"))
    rows.append(group_test(bw, rebuild & (bw["d_n"] >= 7), "d7_neg_share", "H1 민감도: D+7 이후 재건 중심 발표만", "-"))
    rows.append(group_test(bw, apol_only, "d7_neg_share", "H1a 사과만 담은 발표 뒤 부정 감소", "-"))
    rows.append(group_test(bw, apol_only, "d7_apology_issue", "H1b 사과만 담은 발표 뒤 사과 평가 쟁점 증가", "+"))
    rows.append(diff_test(bw, full, apol_only, "d7_neg_share", "H2 사과+보상+시정 대 사과만, 부정 변화 차 (음수면 가설 방향)"))
    rows.append(diff_test(bw, bw["has_comp"] + bw["has_corrective"] > 0, apol_only, "d7_neg_share",
                          "H2 보조: 보상이나 시정 포함 대 사과만"))
    rows.append(group_test(bw, comp, "d7_comp", "H2 보상 발표 뒤 보상 쟁점 증가", "+"))
    rows.append(group_test(bw, defense, "d7_anger", "H3 방어 중심 발표 뒤 분노 비율 증가", "+"))
    rows.append(group_test(bw, defense, "d7_blame", "H3 방어 중심 발표 뒤 책임 추궁 증가", "+"))
    rows.append(diff_test(bw, defense, rebuild, "d7_anger", "H3 보조: 방어 중심 대 재건 중심, 분노 변화 차"))
    rows.append(group_test(bw, defense, "d7_log_mentions", "H4 방어 중심 발표 뒤 언급량 증가 (로그 비)", "+"))
    rows.append(group_test(bw, defense & (bw["d_n"] >= 7), "d7_log_mentions", "H4 민감도: D+7 이후 방어 중심 발표만", "+"))
    rows.append(diff_test(bw, defense, rebuild, "d7_log_mentions", "H4 보조: 방어 중심 대 재건 중심, 언급량 변화 차"))
    return pd.DataFrame(rows)


def h5(daily: pd.DataFrame) -> pd.DataFrame:
    """H5. 언급량과 neg_share가 정점에서 각자 나중 수준(D+91 ~ D+180 평균)까지의 거리 절반을 회복하는 데 걸린 날.
    사고 전 기준선이 없는 기업이 있어 01 문서의 '기준선 대비' 정의 대신 나중 수준을 기준으로 바꿨다."""
    rows = []
    for co in CO_ORDER:
        d = daily[(daily["company"] == co) & (daily["platform"] == "ALL")].sort_values("d_n").reset_index(drop=True)
        n7 = d["n_labeled"].rolling(7, min_periods=1).sum()
        m = d["n_labeled"].rolling(7, min_periods=1).mean()
        neg = (d["n_neg"].rolling(7, min_periods=1).sum() / n7).where(n7 >= 30)
        late = d["d_n"].between(91, 180)
        out = {"company": co}
        for name, s, lo_late in [("mentions", m, m[late].mean()),
                                 ("neg_share", neg, d.loc[late, "n_neg"].sum() / d.loc[late, "n_labeled"].sum())]:
            rng = d["d_n"].between(0, 30)
            i = int(s[rng].idxmax())
            peak, pd_ = s[i], int(d.loc[i, "d_n"])
            half = peak - (peak - lo_late) / 2
            after = d[(d["d_n"] > pd_) & (s <= half)]
            out.update({f"{name}_peak": peak, f"{name}_peak_d_n": pd_, f"{name}_late": lo_late,
                        f"{name}_drop_pct": (peak - lo_late) / peak * 100 if peak else np.nan,
                        f"{name}_half_days": int(after["d_n"].iloc[0]) - pd_ if len(after) else np.nan})
        rows.append(out)
    return pd.DataFrame(rows)


def rq1(bundles: pd.DataFrame, daily: pd.DataFrame, a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RQ1. 묶음 x 플랫폼 7일 neg_share 차이와 플랫폼 사이 순위상관, 플랫폼별 쟁점 구성."""
    rows = []
    for _, b in bundles.iterrows():
        for pf in ["NNEWS", "BLOG", "BOBAE", "YOUTUBE"]:
            day = daily[(daily["company"] == b["company"]) & (daily["platform"] == pf)]
            pre, post = window(day, b["d_n"] - 7, b["d_n"] - 1), window(day, b["d_n"], b["d_n"] + 6)
            if min(pre["n_labeled"], post["n_labeled"]) < 30:
                continue
            rows.append({"bundle_id": b["bundle_id"], "platform": pf,
                         "d7_neg_share": ratios(post)["neg_share"] - ratios(pre)["neg_share"]})
    long = pd.DataFrame(rows)
    wide = long.pivot(index="bundle_id", columns="platform", values="d7_neg_share")
    cor = []
    pfs = list(wide.columns)
    for i, x in enumerate(pfs):
        for y in pfs[i + 1:]:
            both = wide[[x, y]].dropna()
            if len(both) >= 5:
                r, p = stats.spearmanr(both[x], both[y])
                same = float((np.sign(both[x]) == np.sign(both[y])).mean())
                cor.append({"pair": f"{PF_KO[x]} - {PF_KO[y]}", "n_bundles": len(both), "spearman": r, "p": p,
                            "same_direction": same})
    iss = ["issue_blame", "issue_comp", "issue_fear", "issue_churn", "issue_lawsuit", "issue_apology", "issue_external"]
    comp = a.groupby("platform")[iss].apply(lambda x: (x == "1").mean()).T
    return long, pd.DataFrame(cor), comp


def rq2(a: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """RQ2. 기업별 부정 글 중 감정 비율과 카이제곱 (감정 라벨 정확도가 낮아 참고용)."""
    neg = a[(a["sentiment"] == "부정") & (a["emotion"] != "")]
    tab = pd.crosstab(neg["company"], neg["emotion"])
    p = stats.chi2_contingency(tab)[1]
    share = tab.div(tab.sum(axis=1), axis=0).reindex(CO_ORDER)
    share["유출 규모"] = [SCALE[c] for c in share.index]
    return share, p


def rq3(daily: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """RQ3. 뒤에 터진 사고의 D0 전후 7일에 앞선 기업의 언급량, neg_share, 외부 비난 쟁점, 그 기업 언급 비율."""
    rows = []
    for later in CO_ORDER:
        ld = pd.Timestamp(d0(later))
        for earlier in CO_ORDER:
            if earlier == later or pd.Timestamp(d0(earlier)) >= ld:
                continue
            e = (ld - pd.Timestamp(d0(earlier))).days
            day = daily[(daily["company"] == earlier) & (daily["platform"] == "ALL")]
            pre, post = window(day, e - 7, e - 1), window(day, e, e + 6)
            ca = a[(a["company"] == earlier)].assign(d=lambda x: x["d_n"].astype(int))
            def mention_share(lo: int, hi: int) -> float:
                w = ca[ca["d"].between(lo, hi)]
                return float(w["co_mention"].str.contains(later).mean()) if len(w) else np.nan
            rp, rq = ratios(pre), ratios(post)
            rows.append({"earlier": earlier, "later": later, "later_d0_as_earlier_d_n": e,
                         "mentions_pre": rp["mentions"], "mentions_post": rq["mentions"],
                         "neg_share_pre": rp["neg_share"], "neg_share_post": rq["neg_share"],
                         "neg_p": two_prop(pre["n_neg"], pre["n_labeled"], post["n_neg"], post["n_labeled"]),
                         "external_pre": pre["n_issue_external"] / pre["n_docs"] if pre["n_docs"] else np.nan,
                         "external_post": post["n_issue_external"] / post["n_docs"] if post["n_docs"] else np.nan,
                         "co_mention_pre": mention_share(e - 7, e - 1), "co_mention_post": mention_share(e, e + 6)})
    return pd.DataFrame(rows)


def proposition(cs: pd.DataFrame) -> pd.DataFrame:
    """기업 비교 명제: 대응 일관성이 높을수록 버즈 지속기간이 짧다 (사례 비교)."""
    t = cs.set_index("company").reindex(CO_ORDER)
    return t[["consistency", "rebuild", "diminish", "buzz_end10_d_n", "buzz_end20_d_n", "peak_d_n",
              "halflife_mentions_days", "reignitions"]]


# ---------- 그림과 문서 ----------

def timeline(daily: pd.DataFrame, bundles: pd.DataFrame) -> None:
    """기업별 언급량(7일 평균)과 neg_share(7일)에 발표 묶음을 표시한 그림."""
    FIG.mkdir(parents=True, exist_ok=True)
    color = {"재건 중심": "#2e9c6a", "방어 중심": "#c0392b", "혼합": "#8e8e8e", "점수 없음": "#bbbbbb"}
    for co in CO_ORDER:
        d = daily[(daily["company"] == co) & (daily["platform"] == "ALL")].sort_values("d_n")
        n7 = d["n_labeled"].rolling(7, min_periods=1).sum()
        neg = (d["n_neg"].rolling(7, min_periods=1).sum() / n7).where(n7 >= 30)
        fig, ax = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
        ax[0].plot(d["d_n"], d["n_labeled"].rolling(7, min_periods=1).mean(), color="#2f6fb5", lw=2)
        ax[0].set_ylabel("하루 글 수 (7일 평균)")
        ax[1].plot(d["d_n"], neg, color="#444444", lw=2)
        ax[1].set_ylabel("부정 비율 neg_share (7일)")
        ax[1].set_xlabel(f"D0({d0(co)})로부터 일수")
        for _, b in bundles[bundles["company"] == co].iterrows():
            for a_ in ax:
                a_.axvline(b["d_n"], color=color[b["type_center"]], lw=1, alpha=0.7)
        ext = pd.read_csv(EV / "external_events.csv", encoding="utf-8-sig")
        ext = ext[ext["company"].isin([co, "ALL"])]
        for dn in (pd.to_datetime(ext["date"]) - pd.Timestamp(d0(co))).dt.days:
            if -14 <= dn <= 180:
                for a_ in ax:
                    a_.axvline(dn, color="#222222", lw=1, ls=":", alpha=0.8)
        handles = [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in color.items() if k not in ("점수 없음", "혼합")]
        handles.append(plt.Line2D([], [], color="#222222", lw=1, ls=":", label="외부 사건"))
        ax[0].legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
        ax[0].set_title(f"{CO_KO[co]}: 언급량과 부정 비율, 실선은 대응 발표, 점선은 외부 사건")
        for a_ in ax:
            a_.spines[["top", "right"]].set_visible(False)
            a_.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / f"timeline_{co}.png", dpi=150)
        plt.close(fig)


def fmt(v: object, nd: int = 3) -> str:
    """표에 쓸 숫자 문자열."""
    if v is pd.NA or v is None:
        return "-"
    if isinstance(v, (float, np.floating)):
        return "-" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, nd: int = 3) -> str:
    """마크다운 표."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v, nd) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def verdict(r: pd.Series) -> str:
    """방향과 신뢰구간으로 판정 문구를 만든다."""
    if r.get("n", 0) in (0, "0") or pd.isna(r.get("mean")):
        return "판정 불가 (해당 발표 없음)"
    if "expected" in r and isinstance(r["expected"], str):
        if r["n"] < MIN_BUNDLES:
            return f"표본 부족 (묶음 {r['n']}개, 참고만)"
        if r["direction_ok"] and r["ci_excludes_0"]:
            return "지지"
        if r["direction_ok"]:
            return "방향은 맞으나 불확실"
        return "지지 안 됨"
    return "참고"


def write_doc(bundles: pd.DataFrame, bw: pd.DataFrame, tests: pd.DataFrame, it: pd.DataFrame, h5t: pd.DataFrame,
              prop: pd.DataFrame, cor: pd.DataFrame, comp: pd.DataFrame, rq2t: pd.DataFrame, rq2p: float,
              rq3t: pd.DataFrame) -> None:
    """결과 문서를 쓴다 (집계값만)."""
    t = tests.copy()
    t["판정"] = [verdict(r) for _, r in t.iterrows()]
    show = t[["test", "n", "mean", "ci_lo", "ci_hi", "wilcoxon_p", "mannwhitney_p", "n_down", "n_up", "판정"]].rename(
        columns={"test": "검정", "n": "묶음 수", "mean": "평균 차이", "ci_lo": "95% 하한", "ci_hi": "95% 상한",
                 "wilcoxon_p": "Wilcoxon p", "mannwhitney_p": "Mann-Whitney p", "n_down": "감소", "n_up": "증가"})
    show[["감소", "증가"]] = show[["감소", "증가"]].astype("Int64")
    bshow = bw[["bundle_id", "events", "type_center", "type_combo", "n_pre7", "n_post7", "pre7_neg_share",
                "post7_neg_share", "d7_neg_share", "p7_neg_share", "d7_anger", "d7_log_mentions"]].rename(columns={
        "bundle_id": "묶음", "events": "발표", "type_center": "중심", "type_combo": "조합", "n_pre7": "전 글",
        "n_post7": "후 글", "pre7_neg_share": "전 부정", "post7_neg_share": "후 부정", "d7_neg_share": "차이",
        "p7_neg_share": "p", "d7_anger": "분노 차이", "d7_log_mentions": "언급량 로그비"})
    counts = bundles.groupby(["type_center", "type_combo"]).size().unstack(fill_value=0)
    counts.insert(0, "중심 \\ 조합", counts.index)
    lines = [
        "# 15. 가설 검정 결과 (1차, 전체 실행)",
        "",
        "`python scripts/test_hypotheses.py`가 만든 문서다. 가설은 [01_research_design.md](01_research_design.md), "
        "설계와 정의는 스크립트 머리말, 근거 문헌은 [13_criteria_references.md](13_criteria_references.md). "
        "세부 결과 CSV는 드라이브 `analysis/hypotheses/`. 사건이 3건이고 발표가 몰려 있어 **관련성**으로 해석하며, "
        "여러 검정을 했으므로 p값은 참고로만 본다. 판정은 기대 방향이 맞고 부트스트랩 95% 신뢰구간이 0을 넘지 않으면 \"지지\"로 적었다.",
        "",
        "## 발표 묶음",
        "",
        f"발표 41개를 같은 기업, 같은 날로 묶어 {len(bundles)}개 묶음을 만들었다. 유형은 문장 코딩 final 기준이다.",
        "",
        md(counts.reset_index(drop=True), 0),
        "",
        "- 재건 중심: 재건 점수 > 부인 + 축소. 방어 중심: 부인 + 축소 + 피해자 강조 비율 >= 재건. 혼합: 그 밖.",
        "- 사과만: 사과 문장은 있고 보상, 재발 방지 문장은 없음. 사과+일부: 사과와 보상 또는 재발 방지 중 하나.",
        "",
        "## 가설 판정",
        "",
        md(show),
        "",
        "## 단절 시계열 (전후 14일, 발표 직후 neg_share 수준 변화)",
        "",
        md(it.groupby("type_center").agg(묶음=("bundle_id", "size"), 수준변화_평균=("level", "mean"),
                                         유의하게_감소=("level", lambda s: int(((s < 0) & (it.loc[s.index, "level_p"] < .05)).sum())),
                                         유의하게_증가=("level", lambda s: int(((s > 0) & (it.loc[s.index, "level_p"] < .05)).sum())))
           .reset_index().rename(columns={"type_center": "중심"})),
        "",
        "## H5. 관심 감소와 평가 회복의 분리",
        "",
        "사고 전 기준선이 없는 기업(쿠팡, 롯데카드)이 있어, 정점(D0 ~ D+30)에서 나중 수준(D+91 ~ D+180 평균)까지 거리의 절반을 "
        "회복하는 데 걸린 날로 바꿔 쟀다. 언급량 회복이 부정 비율 회복보다 빠르면 가설 방향이다.",
        "",
        md(h5t[["company", "mentions_peak_d_n", "mentions_drop_pct", "mentions_half_days", "neg_share_peak",
                "neg_share_late", "neg_share_drop_pct", "neg_share_half_days"]].rename(columns={
            "company": "기업", "mentions_peak_d_n": "언급량 정점(D+n)", "mentions_drop_pct": "언급량 감소율(%)",
            "mentions_half_days": "언급량 절반 회복(일)", "neg_share_peak": "부정 정점", "neg_share_late": "부정 나중",
            "neg_share_drop_pct": "부정 감소율(%)", "neg_share_half_days": "부정 절반 회복(일)"}), 2),
        "",
        "## 기업 비교 명제 (일관성이 높을수록 버즈가 짧다, 사례 비교)",
        "",
        md(prop.reset_index().rename(columns={"company": "기업", "consistency": "일관성", "rebuild": "재건",
                                              "diminish": "축소", "buzz_end10_d_n": "버즈 종료 10%(D+n)",
                                              "buzz_end20_d_n": "버즈 종료 20%(D+n)", "peak_d_n": "정점(D+n)",
                                              "halflife_mentions_days": "언급량 반감기", "reignitions": "재점화"}), 3),
        "",
        "## RQ1. 플랫폼 비교",
        "",
        "같은 발표 묶음의 7일 neg_share 차이가 플랫폼 사이에 같은 방향인지 본다 (전후 각 30건 이상인 경우만).",
        "",
        md(cor.rename(columns={"pair": "플랫폼 쌍", "n_bundles": "묶음 수", "spearman": "Spearman", "p": "p",
                               "same_direction": "같은 방향 비율"})),
        "",
        "플랫폼별 쟁점 비율 (분석 대상 중):",
        "",
        md(comp.rename(columns=PF_KO).reset_index().rename(columns={"index": "쟁점"})),
        "",
        "## RQ2. 유출 규모와 공포 (감정 라벨 정확도 0.4대라 참고용)",
        "",
        md(rq2t.reset_index().rename(columns={"company": "기업"})),
        "",
        f"기업과 감정 분포의 카이제곱 p = {rq2p:.2g}. 글 수가 많아 작은 차이도 유의하게 나오므로 비율 크기로 본다.",
        "",
        "## RQ3. 뒤에 터진 사고가 앞선 기업 여론을 다시 건드리나",
        "",
        md(rq3t.rename(columns={"earlier": "앞선 기업", "later": "뒤 사고", "later_d0_as_earlier_d_n": "앞선 기업 기준 D+n",
                                "mentions_pre": "언급량 전", "mentions_post": "언급량 후", "neg_share_pre": "부정 전",
                                "neg_share_post": "부정 후", "neg_p": "부정 p", "external_pre": "외부 비난 전",
                                "external_post": "외부 비난 후", "co_mention_pre": "뒤 기업 언급 전",
                                "co_mention_post": "뒤 기업 언급 후"}), 3),
        "",
        "RQ3 첫 행(롯데카드, KT)은 두 사고가 5일 차이로 거의 동시에 터져 롯데카드 자체의 초기 급등과 겹친다. 전이로 해석하지 않는다.",
        "",
        "## 묶음별 결과",
        "",
        f"전후 7일 중 한쪽 라벨링 글이 {MIN_N}건 미만이면 차이를 비웠다 (D0 발표)."
        "",
        md(bshow),
        "",
        "## 그림",
        "",
        *[f"![{CO_KO[c]}](figures/timeline_{c}.png)" for c in CO_ORDER],
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """모든 검정을 돌려 CSV, 그림, 문서를 만든다."""
    daily = pd.read_csv(DATA / "analysis" / "daily.csv", encoding=CONFIG["encoding"])
    cs = pd.read_csv(DATA / "analysis" / "company_summary.csv", encoding=CONFIG["encoding"])
    docs = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False,
                       encoding=CONFIG["encoding"], usecols=["company", "platform", "d_n", "in_analysis", "sentiment",
                                                             "emotion", "co_mention", "issue_blame", "issue_comp",
                                                             "issue_fear", "issue_churn", "issue_lawsuit",
                                                             "issue_apology", "issue_external"])
    a = docs[docs["in_analysis"] == "1"]
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = make_bundles()
    bw = bundle_windows(bundles, daily)
    tests = run_hypotheses(bw)
    it = its(bundles, daily)
    h5t = h5(daily)
    prop = proposition(cs)
    long, cor, comp = rq1(bundles, daily, a)
    rq2t, rq2p = rq2(a)
    rq3t = rq3(daily, a)
    for name, df in [("bundles", bw), ("tests", tests), ("its", it), ("h5", h5t), ("proposition", prop.reset_index()),
                     ("rq1_platform_deltas", long), ("rq1_correlations", cor), ("rq1_issues", comp.reset_index()),
                     ("rq2_emotions", rq2t.reset_index()), ("rq3_spillover", rq3t)]:
        df.to_csv(OUT / f"{name}.csv", index=False, encoding=CONFIG["encoding"])
    timeline(daily, bundles)
    write_doc(bundles, bw, tests, it, h5t, prop, cor, comp, rq2t, rq2p, rq3t)
    print(f"저장: {OUT}, {DOC}")
    print(tests[["test", "n", "mean", "ci_lo", "ci_hi"]].to_string())


if __name__ == "__main__":
    main()
