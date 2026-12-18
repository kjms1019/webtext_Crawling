"""피드백 2: 가설별 통계적 검정. 라벨이 바뀌면 같은 명령으로 다시 돌린다.

계획과 결정 근거는 docs/research/sangun_stat_tests_plan.md, 결과는 docs/research/sangun_stat_tests_<tag>.md.
공통 스크립트(aggregate.py, test_hypotheses.py)와 공통 파일은 고치지 않는다. 라벨에서 일별 집계까지 이 파일 안에서
다시 만들기 때문에 새 라벨 파일 하나만 주면 처음부터 끝까지 같은 과정이 돈다.

실행 (저장소 루트에서)

    python research/sangun/stat_tests.py                                  # 지금 docs_labeled.csv (tag=base)
    python research/sangun/stat_tests.py --labels 새라벨.csv --tag bert     # 라벨 칸만 바꿔 끼워 다시
    python research/sangun/stat_tests.py --docs 새_docs_labeled.csv --tag v2  # docs_labeled.csv 전체를 바꿔 다시
    python research/sangun/stat_tests.py --compare base bert              # 두 실행의 판정 비교표

--labels 파일 형식 (CSV, UTF-8): 키 칸 + 바꿀 라벨 칸. 없는 칸은 기존 값을 그대로 쓴다.
- 키: `key`(= company|doc_id) 또는 `company`와 `doc_id` 두 칸. doc_id만으로는 기업 사이에 겹치는 값이 있다.
- 라벨 칸: label_ok(1/0), llm_relevant(1/0), sentiment(부정/중립/긍정 또는 negative/neutral/positive),
  emotion(분노/불안과 공포/불신과 냉소/기타 또는 anger/anxiety/distrust/other),
  issue_blame, issue_comp, issue_fear, issue_churn, issue_lawsuit, issue_apology, issue_external (1/0).
- 라벨링 대상인데 파일에 없는 글은 기존 라벨을 쓰고 개수를 경고한다(--missing drop이면 라벨링 안 된 글로 뺀다).

출력: DATA/analysis/stat_tests/<tag>/ 아래 CSV와 run_info.json, docs/research/sangun_stat_tests_<tag>.md(집계값만).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.schema import CONFIG, DATA, d0  # noqa: E402

ENC = CONFIG["encoding"]
EV = DATA / "events"
DOCS_DIR = ROOT / "docs" / "research"
CO_ORDER = ["KT", "LOTTECARD", "COUPANG"]
CO_KO = {"KT": "KT", "LOTTECARD": "롯데카드", "COUPANG": "쿠팡"}
PF_ORDER = ["NNEWS", "BLOG", "BOBAE", "YOUTUBE"]
PF_KO = {"NNEWS": "뉴스 댓글", "BLOG": "블로그", "BOBAE": "보배드림", "YOUTUBE": "유튜브", "ALL": "합계"}
DAYS = range(-14, 181)
ISSUES = ["issue_blame", "issue_comp", "issue_fear", "issue_churn", "issue_lawsuit", "issue_apology", "issue_external"]
ISSUE_KO = {"issue_blame": "책임 추궁", "issue_comp": "보상", "issue_fear": "불안과 2차 피해", "issue_churn": "이탈",
            "issue_lawsuit": "소송", "issue_apology": "사과 평가", "issue_external": "외부 비난"}
EMO = {"anger": "분노", "fear": "불안과 공포", "distrust": "불신과 냉소"}
LABEL_COLS = ["label_ok", "llm_relevant", "sentiment", "emotion", *ISSUES]
SENT_MAP = {"negative": "부정", "neg": "부정", "neutral": "중립", "neu": "중립", "positive": "긍정", "pos": "긍정"}
EMO_MAP = {"anger": "분노", "anxiety": "불안과 공포", "fear": "불안과 공포", "distrust": "불신과 냉소", "other": "기타"}
SLIM = ["doc_id", "platform", "company", "doc_type", "unit_id", "d_n", "relevant", "in_window", "dup_of", "co_mention",
        "in_analysis", *LABEL_COLS]

# 공통 스크립트(scripts/test_hypotheses.py)와 같은 정의
DENY = ["attack_accuser", "denial", "scapegoat"]
DIMINISH = ["excuse", "justification"]
BOLSTER = ["reminder", "ingratiation", "victimage"]
STRAT_COLS = DENY + DIMINISH + ["compensation", "apology"] + BOLSTER
MIN_N = 30          # 전후 한쪽 라벨링 글이 이보다 적으면 그 묶음의 차이는 비운다
MIN_BUNDLES = 5     # 한 집단 검정의 최소 묶음 수
MIN_GROUP = 3       # 두 집단 비교에서 작은 쪽의 최소 묶음 수
RADIUS = 14         # 위약 날짜를 뽑는 범위 (발표일 ±14일, 같은 기업, 발표 없는 날)
ALPHA = 0.05
# 동등성 범위 (분석 전 고정, 계획 문서 4절). 비율은 ±5%p, 언급량 로그비는 ±log(1.25)
MARGIN = {"neg_share": 0.05, "neg_ratio": 0.05, "anger": 0.05, "blame": 0.05, "comp": 0.05, "apology_issue": 0.05,
          "log_mentions": float(np.log(1.25))}


# ---------------------------------------------------------------- 입력

def file_md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_docs(docs_path: Path) -> pd.DataFrame:
    """docs_labeled.csv 형식에서 필요한 칸만 읽는다."""
    head = pd.read_csv(docs_path, nrows=0, encoding=ENC).columns
    miss = [c for c in SLIM if c not in head]
    if miss:
        raise SystemExit(f"{docs_path}에 칸이 없습니다: {miss}")
    d = pd.read_csv(docs_path, dtype=str, keep_default_na=False, encoding=ENC, usecols=SLIM)
    d["key"] = d["company"] + "|" + d["doc_id"]
    return d


def normalize_labels(lab: pd.DataFrame) -> pd.DataFrame:
    """영어 표기와 True/False 같은 값을 docs_labeled 값으로 맞추고, 허용되지 않은 값은 멈춘다."""
    lab = lab.copy()
    if "sentiment" in lab:
        s = lab["sentiment"].str.strip()
        lab["sentiment"] = s.str.lower().map(SENT_MAP).fillna(s)
        bad = set(lab["sentiment"]) - {"부정", "중립", "긍정", ""}
        if bad:
            raise SystemExit(f"sentiment 값 확인: {sorted(bad)[:5]}")
    if "emotion" in lab:
        s = lab["emotion"].str.strip()
        lab["emotion"] = s.str.lower().map(EMO_MAP).fillna(s)
        bad = set(lab["emotion"]) - {"분노", "불안과 공포", "불신과 냉소", "기타", ""}
        if bad:
            raise SystemExit(f"emotion 값 확인: {sorted(bad)[:5]}")
    for c in ["label_ok", "llm_relevant", *ISSUES]:
        if c in lab:
            v = lab[c].str.strip().str.lower().replace({"true": "1", "false": "0", "1.0": "1", "0.0": "0"})
            bad = set(v) - {"1", "0", ""}
            if bad:
                raise SystemExit(f"{c} 값 확인 (1/0만): {sorted(bad)[:5]}")
            lab[c] = v
    return lab


def apply_labels(d: pd.DataFrame, labels_path: Path, missing: str) -> tuple[pd.DataFrame, dict]:
    """새 라벨 파일의 칸으로 기존 라벨을 바꾸고 in_analysis를 merge_labels.py와 같은 규칙으로 다시 만든다."""
    lab = pd.read_csv(labels_path, dtype=str, keep_default_na=False, encoding=ENC)
    if "key" not in lab:
        if not {"company", "doc_id"} <= set(lab.columns):
            raise SystemExit("라벨 파일에 key 칸, 또는 company와 doc_id 칸이 있어야 합니다.")
        lab["key"] = lab["company"] + "|" + lab["doc_id"]
    if lab["key"].duplicated().any():
        raise SystemExit(f"라벨 파일에 같은 key가 {lab['key'].duplicated().sum()}번 겹칩니다.")
    cols = [c for c in LABEL_COLS if c in lab.columns]
    if not cols:
        raise SystemExit(f"라벨 파일에 바꿀 라벨 칸이 없습니다. 쓸 수 있는 칸: {LABEL_COLS}")
    lab = normalize_labels(lab[["key", *cols]]).set_index("key")
    target = (d["relevant"] == "1") & (d["in_window"] == "1") & (d["dup_of"] == "")
    hit = d["key"].isin(lab.index)
    info = {"labels_rows": len(lab), "labels_cols": cols, "target_docs": int(target.sum()),
            "target_matched": int((target & hit).sum()), "unknown_keys": int((~lab.index.isin(d["key"])).sum())}
    m = lab.reindex(d.loc[hit, "key"])
    for c in cols:
        d.loc[hit, c] = m[c].to_numpy()
    if missing == "drop":
        d.loc[target & ~hit, "label_ok"] = ""
    info["target_missing"] = int((target & ~hit).sum())
    # 규칙: 관련 없음이면 감성 이하 비움, 부정이 아니면 감정 비움 (merge_labels.py와 같음)
    rel = d["llm_relevant"] == "1"
    d.loc[~rel, ["sentiment", "emotion"]] = ""
    d.loc[d["sentiment"] != "부정", "emotion"] = ""
    d["in_analysis"] = (target & (d["label_ok"] == "1") & rel).astype(int).astype(str)
    if info["target_missing"]:
        print(f"주의: 라벨링 대상 {info['target_docs']:,}건 중 {info['target_missing']:,}건이 새 라벨 파일에 없습니다 "
              f"({'기존 라벨 사용' if missing == 'keep' else '라벨링 안 된 글로 처리'}).")
    if info["unknown_keys"]:
        print(f"주의: 라벨 파일의 {info['unknown_keys']:,}개 key가 docs에 없습니다.")
    return d, info


# ---------------------------------------------------------------- 일별 집계 (scripts/aggregate.py와 같은 정의)

def daily_counts(d: pd.DataFrame) -> pd.DataFrame:
    """라벨링한 글(label_ok=1)을 기업 x 플랫폼(+ALL) x d_n으로 센다. n_labeled = 라벨링한 글, n_docs = 분석 대상."""
    a = d[d["label_ok"] == "1"]
    x = pd.DataFrame({
        "company": a["company"], "platform": a["platform"], "d_n": pd.to_numeric(a["d_n"]).astype(int),
        "n_labeled": 1, "n_docs": (a["in_analysis"] == "1").astype(int),
        "n_neg": (a["sentiment"] == "부정").astype(int),
        **{f"n_{k}": (a["emotion"] == v).astype(int) for k, v in EMO.items()},
        **{f"n_{c}": (a[c] == "1").astype(int) for c in ISSUES}})
    cnt = [c for c in x.columns if c.startswith("n_")]
    g = pd.concat([x, x.assign(platform="ALL")]).groupby(["company", "platform", "d_n"])[cnt].sum()
    full = pd.MultiIndex.from_product([CO_ORDER, [*PF_ORDER, "ALL"], list(DAYS)], names=g.index.names)
    return g.reindex(full, fill_value=0).reset_index()


def validate_daily(daily: pd.DataFrame) -> float | None:
    """기존 analysis/daily.csv와 합계 칸이 같은지 확인한다 (라벨을 바꾸지 않은 실행에서만 의미 있음)."""
    p = DATA / "analysis" / "daily.csv"
    if not p.exists():
        return None
    old = pd.read_csv(p, encoding=ENC)
    cols = ["n_labeled", "n_docs", "n_neg", "n_anger", "n_issue_comp", "n_issue_blame"]
    m = daily.merge(old[["company", "platform", "d_n", *cols]], on=["company", "platform", "d_n"], suffixes=("", "_old"))
    return float(max((m[c] - m[f"{c}_old"]).abs().max() for c in cols))


def window_ratios(day: pd.DataFrame, lo: int, hi: int) -> dict:
    """[lo, hi] 구간 합으로 비율 지표."""
    w = day[(day["d_n"] >= lo) & (day["d_n"] <= hi)]
    s = w.drop(columns=["company", "platform", "d_n"]).sum()

    def div(a: float, b: float) -> float:
        return a / b if b else np.nan
    return {"n": s["n_labeled"], "n_neg": s["n_neg"], "neg_share": div(s["n_neg"], s["n_labeled"]),
            "neg_ratio": div(s["n_neg"], s["n_docs"]), "anger": div(s["n_anger"], s["n_neg"]),
            "blame": div(s["n_issue_blame"], s["n_docs"]), "comp": div(s["n_issue_comp"], s["n_docs"]),
            "apology_issue": div(s["n_issue_apology"], s["n_docs"]), "mentions": s["n_labeled"] / max(len(w), 1)}


METRICS = ["neg_share", "neg_ratio", "anger", "blame", "comp", "apology_issue", "log_mentions"]


def deltas_at(day: pd.DataFrame, e: int, k: int) -> dict:
    """발표일 e의 전 k일 [e-k, e-1]과 후 k일 [e, e+k-1] 차이. 한쪽 글이 MIN_N 미만이면 비운다."""
    pre, post = window_ratios(day, e - k, e - 1), window_ratios(day, e, e + k - 1)
    ok = min(pre["n"], post["n"]) >= MIN_N
    out = {f"n_pre{k}": pre["n"], f"n_post{k}": post["n"]}
    for m in METRICS[:-1]:
        out[f"pre{k}_{m}"], out[f"post{k}_{m}"] = pre[m], post[m]
        out[f"d{k}_{m}"] = post[m] - pre[m] if ok else np.nan
    out[f"d{k}_log_mentions"] = np.log((post["mentions"] + 1) / (pre["mentions"] + 1)) if ok else np.nan
    return out


# ---------------------------------------------------------------- 발표 묶음 (scripts/test_hypotheses.py와 같은 정의)

def event_file(name: str) -> Path:
    for p in (EV / name, EV / f"★{name}"):
        if p.exists():
            return p
    raise SystemExit(f"{EV}에 {name}(또는 ★{name})이 없습니다.")


def make_bundles() -> pd.DataFrame:
    """발표 41개를 같은 기업, 같은 날로 묶고 중심 유형과 조합 유형을 붙인다. 라벨과 무관하다."""
    s = pd.read_csv(EV / "response_sentences.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    s = s[s["coder"] == "final"].copy()
    cols = STRAT_COLS + ["corrective"]
    s[cols] = s[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    s["is_strategy"] = (s[STRAT_COLS].sum(axis=1) > 0).astype(int)
    g = s.groupby("event_id")[cols + ["is_strategy"]].sum()
    n = g["is_strategy"].replace(0, np.nan)
    flags = pd.DataFrame({"has_apology": (g["apology"] > 0).astype(int), "has_comp": (g["compensation"] > 0).astype(int),
                          "has_corrective": (g["corrective"] > 0).astype(int),
                          "victimage_share": (g["victimage"] / n).fillna(0)})
    ev = pd.read_csv(event_file("response_scores_summary_final.csv"), encoding="utf-8-sig").join(flags, on="event_id")
    ev["d_n"] = ev["d_n"].astype(int)
    b = ev.groupby(["company", "d_n"]).agg(
        events=("event_id", " ".join), deny=("deny", "mean"), diminish=("diminish", "mean"),
        rebuild=("rebuild", "mean"), victimage_share=("victimage_share", "mean"), has_apology=("has_apology", "max"),
        has_comp=("has_comp", "max"), has_corrective=("has_corrective", "max")).reset_index()
    defense = b["deny"].fillna(0) + b["diminish"].fillna(0) + b["victimage_share"]
    scored = b["rebuild"].notna()
    b["type_center"] = np.select([~scored, b["rebuild"] > b["deny"] + b["diminish"], defense >= b["rebuild"]],
                                 ["점수 없음", "재건 중심", "방어 중심"], "혼합")
    b["type_combo"] = np.select(
        [(b["has_apology"] == 1) & (b["has_comp"] == 0) & (b["has_corrective"] == 0),
         (b["has_apology"] == 1) & (b["has_comp"] == 1) & (b["has_corrective"] == 1), b["has_apology"] == 1],
        ["사과만", "사과+보상+시정", "사과+일부"], "사과 없음")
    b["bundle_id"] = b["company"] + "-D" + b["d_n"].astype(str)
    return b


def bundle_windows(b: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in b.iterrows():
        day = daily[(daily["company"] == r["company"]) & (daily["platform"] == "ALL")]
        row = r.to_dict()
        for k in (3, 7, 14):
            row.update(deltas_at(day, int(r["d_n"]), k))
        rows.append(row)
    return pd.DataFrame(rows)


def placebo_days(b: pd.DataFrame, daily: pd.DataFrame, k: int = 7) -> pd.DataFrame:
    """발표가 없는 모든 날의 전후 k일 차이 (위약 후보). 같은 기업, 합계(ALL)."""
    bdays = b.groupby("company")["d_n"].apply(set).to_dict()
    rows = []
    for co in CO_ORDER:
        day = daily[(daily["company"] == co) & (daily["platform"] == "ALL")]
        for e in range(min(DAYS) + k, max(DAYS) - k + 2):
            if e in bdays.get(co, set()):
                continue
            rows.append({"company": co, "d_n": e, **deltas_at(day, e, k)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 검정 도구

def hedges_g(x: np.ndarray) -> float:
    n = len(x)
    if n < 2 or np.std(x, ddof=1) == 0:
        return np.nan
    return float(np.mean(x) / np.std(x, ddof=1) * (1 - 3 / (4 * (n - 1) - 1)))


def rank_biserial(x: np.ndarray) -> float:
    """한 표본 Wilcoxon의 순위이연 상관 (양수면 0보다 큰 쪽)."""
    x = x[x != 0]
    if not len(x):
        return np.nan
    r = stats.rankdata(np.abs(x))
    return float((r[x > 0].sum() - r[x < 0].sum()) / r.sum())


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if not len(x) or not len(y):
        return np.nan
    diff = x[:, None] - y[None, :]
    return float(((diff > 0).sum() - (diff < 0).sum()) / diff.size)


def boot_ci(x: np.ndarray, seed: int, reps: int) -> tuple[float, float]:
    """평균의 BCa 95% 신뢰구간 (표본이 작아 BCa가 안 되면 백분위)."""
    if len(x) < 3 or np.all(x == x[0]):
        return (np.nan, np.nan)
    for method in ("BCa", "percentile"):
        try:
            r = stats.bootstrap((x,), np.mean, n_resamples=reps, method=method, random_state=seed)
            lo, hi = r.confidence_interval
            if np.isfinite(lo) and np.isfinite(hi):
                return float(lo), float(hi)
        except Exception:  # noqa: BLE001
            continue
    return (np.nan, np.nan)


def tost_one(x: np.ndarray, margin: float) -> float:
    """한 표본 TOST p (평균이 ±margin 안에 있다). t 분포."""
    n = len(x)
    if n < 3:
        return np.nan
    se = np.std(x, ddof=1) / np.sqrt(n)
    if se == 0:
        return np.nan
    m = np.mean(x)
    p1 = stats.t.sf((m + margin) / se, n - 1)   # H0: mean <= -margin
    p2 = stats.t.cdf((m - margin) / se, n - 1)  # H0: mean >= +margin
    return float(max(p1, p2))


def mde(x: np.ndarray, alpha: float = ALPHA, power: float = 0.8) -> float:
    """한쪽 검정, 검정력 80%로 잡을 수 있는 최소 평균 효과 (t 근사)."""
    n = len(x)
    if n < 3:
        return np.nan
    return float((stats.t.ppf(1 - alpha, n - 1) + stats.t.ppf(power, n - 1)) * np.std(x, ddof=1) / np.sqrt(n))


def placebo_test(bw: pd.DataFrame, cand: pd.DataFrame, mask: pd.Series, metric: str, expect: str,
                 reps: int, seed: int) -> dict:
    """주 검정: 지역 위약 순열 검정. 묶음마다 같은 기업, 발표일 ±RADIUS일 안 발표 없는 날 하나를 뽑아 평균 차이를 내는 일을
    reps번 해서 '발표가 없어도 나올 평균 차이' 분포를 만들고, 실제 평균의 위치로 한쪽 p를 낸다.
    p = (1 + #{위약 평균이 실제 이상으로 기대 방향}) / (1 + reps). 묶음별 초과 차이(실제 - 그 묶음 위약 후보 평균)도 돌려준다."""
    rng = np.random.default_rng(seed)
    b = bw[mask & bw[metric].notna()]
    obs, pools, ids = [], [], []
    for _, r in b.iterrows():
        c = cand[(cand["company"] == r["company"]) & ((cand["d_n"] - r["d_n"]).abs() <= RADIUS) & cand[metric].notna()]
        if len(c):
            obs.append(r[metric])
            pools.append(c[metric].to_numpy())
            ids.append(r["bundle_id"])
    if not obs:
        return {"n": 0}
    obs = np.array(obs)
    draws = np.column_stack([rng.choice(p, reps) for p in pools]).mean(axis=1)
    excess = obs - np.array([p.mean() for p in pools])
    om = obs.mean()
    p_dir = (1 + ((draws <= om) if expect == "-" else (draws >= om)).sum()) / (1 + reps)
    p_opp = (1 + ((draws >= om) if expect == "-" else (draws <= om)).sum()) / (1 + reps)
    return {"n": len(obs), "obs_mean": om, "placebo_mean": draws.mean(), "excess_mean": excess.mean(),
            "placebo_lo": np.percentile(draws, 2.5), "placebo_hi": np.percentile(draws, 97.5),
            "p_placebo": float(p_dir), "p_placebo_opposite": float(p_opp), "_obs": obs, "_excess": excess, "_ids": ids}


def one_group(bw: pd.DataFrame, cand: pd.DataFrame, mask: pd.Series, metric: str, expect: str, label: str,
              hyp: str, primary: bool, reps: int, boot: int, seed: int) -> dict:
    """한 집단(예: 재건 중심 24묶음)의 발표 전후 차이 검정 한 줄."""
    base = {"hypothesis": hyp, "test": label, "metric": metric, "expected": expect, "primary": primary,
            "design": "한 집단: 발표 전후 차이 vs 위약"}
    pl = placebo_test(bw, cand, mask, metric, expect, reps, seed)
    if pl["n"] == 0:
        return {**base, "n": 0}
    x, ex = pl.pop("_obs"), pl.pop("_excess")
    pl.pop("_ids")
    alt = "less" if expect == "-" else "greater"
    lo, hi = boot_ci(x, seed, boot)
    elo, ehi = boot_ci(ex, seed, boot)
    n_dir = int((x < 0).sum()) if expect == "-" else int((x > 0).sum())
    nz = int((x != 0).sum())
    m_key = metric.split("_", 1)[1]
    out = {**base, **pl, "n": len(x), "mean": x.mean(), "ci_lo": lo, "ci_hi": hi, "excess_ci_lo": elo,
           "excess_ci_hi": ehi, "n_expected_dir": n_dir,
           "p_sign": stats.binomtest(n_dir, nz, 0.5, alternative="greater").pvalue if nz else np.nan,
           "p_wilcoxon_raw": stats.wilcoxon(x, alternative=alt).pvalue if len(x) >= 5 and np.any(x != 0) else np.nan,
           "p_wilcoxon_excess": stats.wilcoxon(ex, alternative=alt).pvalue if len(ex) >= 5 and np.any(ex != 0) else np.nan,
           "hedges_g_excess": hedges_g(ex), "rank_biserial_excess": rank_biserial(ex),
           "margin": MARGIN.get(m_key, np.nan), "p_tost_excess": tost_one(ex, MARGIN.get(m_key, np.nan)),
           "mde_excess": mde(ex), "p_main": pl["p_placebo"], "p_main_opposite": pl["p_placebo_opposite"]}
    return out


def two_group(bw: pd.DataFrame, a: pd.Series, b: pd.Series, metric: str, expect: str, label: str, hyp: str,
              primary: bool, reps: int, boot: int, seed: int) -> dict:
    """두 집단의 전후 차이 비교 (a - b). 정확 또는 몬테카를로 순열 검정(평균 차), Cliff δ."""
    x, y = bw.loc[a, metric].dropna().to_numpy(), bw.loc[b, metric].dropna().to_numpy()
    base = {"hypothesis": hyp, "test": label, "metric": metric, "expected": expect, "primary": primary,
            "design": "두 집단: 전후 차이의 차 (순열)", "n": len(x), "n_b": len(y)}
    if len(x) < 1 or len(y) < 1:
        return base
    alt = "less" if expect == "-" else "greater"
    r = stats.permutation_test((x, y), lambda u, v, axis: np.mean(u, axis=axis) - np.mean(v, axis=axis),
                               permutation_type="independent", alternative=alt, n_resamples=reps, random_state=seed,
                               vectorized=True)
    r2 = stats.permutation_test((x, y), lambda u, v, axis: np.mean(u, axis=axis) - np.mean(v, axis=axis),
                                permutation_type="independent", alternative="less" if alt == "greater" else "greater",
                                n_resamples=reps, random_state=seed, vectorized=True)
    rng = np.random.default_rng(seed)
    d = rng.choice(x, (boot, len(x))).mean(1) - rng.choice(y, (boot, len(y))).mean(1)
    m_key = metric.split("_", 1)[1]
    p_tost = np.nan
    if min(len(x), len(y)) >= MIN_GROUP:
        mg = MARGIN.get(m_key, np.nan)
        p1 = stats.ttest_ind(x + mg, y, equal_var=False, alternative="greater").pvalue
        p2 = stats.ttest_ind(x - mg, y, equal_var=False, alternative="less").pvalue
        p_tost = float(max(p1, p2))
    return {**base, "mean": x.mean() - y.mean(), "mean_a": x.mean(), "mean_b": y.mean(),
            "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5)),
            "p_perm": float(r.pvalue), "cliffs_delta": cliffs_delta(x, y),
            "p_mannwhitney": stats.mannwhitneyu(x, y, alternative=alt).pvalue if min(len(x), len(y)) >= 2 else np.nan,
            "margin": MARGIN.get(m_key, np.nan), "p_tost_excess": p_tost,
            "p_main": float(r.pvalue), "p_main_opposite": float(r2.pvalue)}


# ---------------------------------------------------------------- 글 단위 검정 (군집 강건)

def cluster_logit(y: np.ndarray, X: pd.DataFrame, groups: np.ndarray):
    """로지스틱 회귀, 같은 기사, 영상, 본글(unit_id)에 달린 글끼리의 상관을 군집 강건 표준오차로 반영한다."""
    codes = pd.factorize(groups)[0]
    return sm.GLM(y, sm.add_constant(X, has_constant="add"), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": codes})


def bundle_doc_tests(b: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """묶음마다 전 7일과 후 7일 글의 neg_share 차이를 글 단위 로지스틱(군집 강건)으로 검정. 공통 15의 두 비율 z검정을 대체."""
    lab = d[d["label_ok"] == "1"].assign(dn=lambda x: pd.to_numeric(x["d_n"]).astype(int))
    rows = []
    for _, r in b.iterrows():
        e = int(r["d_n"])
        w = lab[(lab["company"] == r["company"]) & lab["dn"].between(e - 7, e + 6)]
        post = (w["dn"] >= e).astype(float)
        n_pre, n_post = int((post == 0).sum()), int((post == 1).sum())
        row = {"bundle_id": r["bundle_id"], "type_center": r["type_center"], "type_combo": r["type_combo"],
               "n_pre": n_pre, "n_post": n_post, "units": w["unit_id"].nunique()}
        if min(n_pre, n_post) >= MIN_N:
            y = (w["sentiment"] == "부정").astype(float).to_numpy()
            try:
                f = cluster_logit(y, pd.DataFrame({"post": post.to_numpy()}), w["unit_id"].to_numpy())
                row.update({"pre": y[post.to_numpy() == 0].mean(), "post": y[post.to_numpy() == 1].mean(),
                            "odds_ratio": float(np.exp(f.params["post"])), "p_cluster": float(f.pvalues["post"])})
            except Exception as ex:  # noqa: BLE001
                row["error"] = str(ex)[:80]
        rows.append(row)
    t = pd.DataFrame(rows)
    t["diff"] = t["post"] - t["pre"]
    ok = t["p_cluster"].notna()
    t.loc[ok, "p_bh"] = multipletests(t.loc[ok, "p_cluster"], method="fdr_bh")[1]
    return t


# ---------------------------------------------------------------- 단절 시계열 메타분석

def its_meta(b: pd.DataFrame, daily: pd.DataFrame, k: int = 14) -> tuple[pd.DataFrame, pd.DataFrame]:
    """묶음마다 전후 14일 일별 neg_share = 추세 + 발표 뒤 수준 변화 + 기울기 변화 + 요일 (WLS, HAC). 수준 변화를 유형별로
    DerSimonian-Laird 무작위효과로 합친다. 공통 15는 '유의한 묶음 수 세기'였다."""
    rows = []
    for _, r in b.iterrows():
        day = daily[(daily["company"] == r["company"]) & (daily["platform"] == "ALL")]
        w = day[(day["d_n"] >= r["d_n"] - k) & (day["d_n"] <= r["d_n"] + k - 1) & (day["n_labeled"] > 0)].copy()
        if len(w) < 2 * k * 0.7 or (w["d_n"] < r["d_n"]).sum() < 5:
            continue
        w["t"] = w["d_n"] - r["d_n"]
        w["post"] = (w["t"] >= 0).astype(float)
        w["t_post"] = w["t"] * w["post"]
        dates = pd.to_datetime([d0(r["company"]).isoformat()] * len(w)) + pd.to_timedelta(w["d_n"].to_numpy(), unit="D")
        dow = pd.get_dummies(pd.Series(dates.dayofweek, index=w.index), prefix="dow", drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([w[["t", "post", "t_post"]].astype(float), dow], axis=1))
        fit = sm.WLS(w["n_neg"] / w["n_labeled"], X, weights=w["n_labeled"]).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        rows.append({"bundle_id": r["bundle_id"], "type_center": r["type_center"], "level": fit.params["post"],
                     "se": fit.bse["post"], "p": fit.pvalues["post"]})
    per = pd.DataFrame(rows)
    pooled = []
    for g, s in per.groupby("type_center"):
        y, v = s["level"].to_numpy(), s["se"].to_numpy() ** 2
        wi = 1 / v
        fe = (wi * y).sum() / wi.sum()
        q = (wi * (y - fe) ** 2).sum()
        dfq = len(y) - 1
        c = wi.sum() - (wi ** 2).sum() / wi.sum()
        tau2 = max(0.0, (q - dfq) / c) if dfq > 0 else 0.0
        ws = 1 / (v + tau2)
        mu = (ws * y).sum() / ws.sum()
        se = np.sqrt(1 / ws.sum())
        pooled.append({"type_center": g, "k": len(y), "pooled_level": mu, "ci_lo": mu - 1.96 * se, "ci_hi": mu + 1.96 * se,
                       "p": float(2 * stats.norm.sf(abs(mu / se))), "tau2": tau2,
                       "I2": max(0.0, (q - dfq) / q) if q > 0 else 0.0})
    return per, pd.DataFrame(pooled)


# ---------------------------------------------------------------- H5

def h5_tests(daily: pd.DataFrame, boot: int, seed: int, platform: str = "ALL") -> pd.DataFrame:
    """H5. 같은 초기 구간(언급량 정점까지 7일)에서 나중 구간(D+91 ~ D+180)으로 갈 때 언급량과 neg_share가 각각 몇 %로 남았나.
    D = log(언급량 잔존율) - log(부정 잔존율) < 0 이면 언급량이 더 많이 줄었다(가설 방향).
    날 단위 부트스트랩(초기 7일은 날 재표집, 나중 90일은 7일 이동 블록)으로 CI와 한쪽 p를 낸다.
    정점은 언급량으로만 고른다(부정 비율의 최대값을 고르면 평균 회귀로 감소가 부풀려진다)."""
    rng = np.random.default_rng(seed)
    rows = []
    for co in CO_ORDER:
        dd = daily[(daily["company"] == co) & (daily["platform"] == platform)].sort_values("d_n").reset_index(drop=True)
        m7 = dd["n_labeled"].rolling(7, min_periods=1).mean()
        rng_ = dd["d_n"].between(0, 30)
        peak = int(dd.loc[m7[rng_].idxmax(), "d_n"])
        early = dd[dd["d_n"].between(peak - 6, peak)]
        late = dd[dd["d_n"].between(91, 180)]
        if late["n_labeled"].sum() < MIN_N or early["n_labeled"].sum() < MIN_N:
            continue
        def stat(e: pd.DataFrame, l_: pd.DataFrame) -> tuple[float, float]:
            rm = l_["n_labeled"].mean() / e["n_labeled"].mean()
            rn = (l_["n_neg"].sum() / l_["n_labeled"].sum()) / (e["n_neg"].sum() / e["n_labeled"].sum())
            return rm, rn
        rm, rn = stat(early, late)
        E = early[["n_labeled", "n_neg"]].to_numpy()
        L = late[["n_labeled", "n_neg"]].to_numpy()
        nb = int(np.ceil(len(L) / 7))
        starts = rng.integers(0, len(L) - 6, size=(boot, nb))
        bl = (starts[:, :, None] + np.arange(7)[None, None, :]).reshape(boot, -1)[:, :len(L)]
        Lb = L[bl]                                    # boot x 90 x 2
        Eb = E[rng.integers(0, len(E), size=(boot, len(E)))]
        rmb = Lb[:, :, 0].mean(1) / Eb[:, :, 0].mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rnb = (Lb[:, :, 1].sum(1) / Lb[:, :, 0].sum(1)) / (Eb[:, :, 1].sum(1) / Eb[:, :, 0].sum(1))
            Db = np.log(rmb) - np.log(rnb)
        Db = Db[np.isfinite(Db)]
        rnb = rnb[np.isfinite(rnb)]
        D = np.log(rm) - np.log(rn)
        rows.append({"company": co, "platform": platform, "early_window": f"D+{peak - 6} ~ D+{peak}",
                     "early_mentions": early["n_labeled"].mean(), "late_mentions": late["n_labeled"].mean(),
                     "early_neg_share": early["n_neg"].sum() / early["n_labeled"].sum(),
                     "late_neg_share": late["n_neg"].sum() / late["n_labeled"].sum(),
                     "mentions_drop_pct": (1 - rm) * 100, "neg_drop_pct": (1 - rn) * 100,
                     "mentions_retained": rm, "neg_retained": rn, "D": D,
                     "D_ci_lo": float(np.percentile(Db, 2.5)), "D_ci_hi": float(np.percentile(Db, 97.5)),
                     "ratio_retained": rn / rm,
                     "p_D": float((1 + (Db >= 0).sum()) / (1 + len(Db))),
                     "neg_drop_ci_lo": float((1 - np.percentile(rnb, 97.5)) * 100),
                     "neg_drop_ci_hi": float((1 - np.percentile(rnb, 2.5)) * 100),
                     "p_neg_declined": float((1 + (rnb >= 1).sum()) / (1 + len(rnb)))})
    return pd.DataFrame(rows)


def h5_doc_test(d: pd.DataFrame, h5: pd.DataFrame) -> pd.DataFrame:
    """H5 보조: 초기 구간 대 나중 구간의 neg_share를 글 단위 로지스틱(unit_id 군집)으로. 부정 비율 자체가 줄었는지."""
    lab = d[d["label_ok"] == "1"].assign(dn=lambda x: pd.to_numeric(x["d_n"]).astype(int))
    rows = []
    for _, r in h5.iterrows():
        lo, hi = [int(s.replace("D+", "")) for s in r["early_window"].split(" ~ ")]
        w = lab[(lab["company"] == r["company"]) & (lab["dn"].between(lo, hi) | lab["dn"].between(91, 180))]
        late = (w["dn"] >= 91).astype(float).to_numpy()
        f = cluster_logit((w["sentiment"] == "부정").astype(float).to_numpy(), pd.DataFrame({"late": late}),
                          w["unit_id"].to_numpy())
        ci = f.conf_int().loc["late"]
        rows.append({"company": r["company"], "odds_ratio_late": float(np.exp(f.params["late"])),
                     "or_ci_lo": float(np.exp(ci[0])), "or_ci_hi": float(np.exp(ci[1])), "p_cluster": float(f.pvalues["late"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- RQ

def bh(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """여러 칸의 p를 한 가족으로 BH 보정해 *_bh 칸을 더한다. 계산 안 된 p(NaN)는 빼고 보정한다."""
    v = t[cols].to_numpy(dtype=float).ravel()
    ok = ~np.isnan(v)
    adj = np.full_like(v, np.nan)
    if ok.any():
        adj[ok] = multipletests(v[ok], method="fdr_bh")[1]
    t[[f"{c}_bh" for c in cols]] = adj.reshape(-1, len(cols))
    return t


def rq1_level(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RQ1. 플랫폼별 neg_share 차이: 글 단위 로지스틱 부정 ~ 플랫폼 + 기업, unit_id 군집. 쟁점 7개도 같은 방식, BH 보정."""
    lab = d[d["label_ok"] == "1"]
    X = pd.get_dummies(lab[["platform", "company"]], drop_first=False, dtype=float)
    X = X.drop(columns=["platform_YOUTUBE", "company_KT"])  # 기준: 유튜브, KT
    pf_cols = [c for c in X.columns if c.startswith("platform_")]
    out = []
    f = cluster_logit((lab["sentiment"] == "부정").astype(float).to_numpy(), X, lab["unit_id"].to_numpy())
    wald = f.wald_test(" , ".join(f"{c} = 0" for c in pf_cols), scalar=True)
    row = {"outcome": "neg_share", "n_docs": len(lab), "clusters": lab["unit_id"].nunique(),
           "wald_chi2": float(wald.statistic), "df": len(pf_cols), "p": float(wald.pvalue)}
    for pf in PF_ORDER:
        Xp = X.copy()
        Xp[pf_cols] = 0.0
        if f"platform_{pf}" in Xp:
            Xp[f"platform_{pf}"] = 1.0
        row[f"pred_{pf}"] = float(f.predict(sm.add_constant(Xp, has_constant="add")).mean())
    for c in pf_cols:
        row[f"OR_{c.replace('platform_', '')}_vs_YOUTUBE"] = float(np.exp(f.params[c]))
    out.append(row)
    a = lab[lab["in_analysis"] == "1"]
    Xa = X.loc[a.index]
    for iss in ISSUES:
        f = cluster_logit((a[iss] == "1").astype(float).to_numpy(), Xa, a["unit_id"].to_numpy())
        wald = f.wald_test(" , ".join(f"{c} = 0" for c in pf_cols), scalar=True)
        row = {"outcome": iss, "n_docs": len(a), "clusters": a["unit_id"].nunique(), "wald_chi2": float(wald.statistic),
               "df": len(pf_cols), "p": float(wald.pvalue)}
        for pf in PF_ORDER:
            row[f"share_{pf}"] = float((a.loc[a["platform"] == pf, iss] == "1").mean())
        out.append(row)
    t = pd.DataFrame(out)
    t["p_bh"] = multipletests(t["p"], method="fdr_bh")[1]
    return t[t["outcome"] == "neg_share"], t[t["outcome"] != "neg_share"]


def rq1_direction(b: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """RQ1. 같은 묶음의 플랫폼별 7일 neg_share 차이가 플랫폼 사이에 같이 움직이나: 쌍별 Spearman, BH 보정."""
    rows = []
    for _, r in b.iterrows():
        for pf in PF_ORDER:
            day = daily[(daily["company"] == r["company"]) & (daily["platform"] == pf)]
            rows.append({"bundle_id": r["bundle_id"], "platform": pf, "d": deltas_at(day, int(r["d_n"]), 7)["d7_neg_share"]})
    wide = pd.DataFrame(rows).pivot(index="bundle_id", columns="platform", values="d")
    out = []
    for i, x in enumerate(PF_ORDER):
        for y in PF_ORDER[i + 1:]:
            both = wide[[x, y]].dropna()
            if len(both) >= 5:
                rho, p = stats.spearmanr(both[x], both[y])
                out.append({"pair": f"{PF_KO[x]} - {PF_KO[y]}", "n_bundles": len(both), "spearman": rho, "p": p,
                            "same_direction": float((np.sign(both[x]) == np.sign(both[y])).mean())})
    t = pd.DataFrame(out)
    if len(t):
        t["p_bh"] = multipletests(t["p"], method="fdr_bh")[1]
    return t


def rq2(d: pd.DataFrame) -> pd.DataFrame:
    """RQ2. 부정 글 중 '불안과 공포' 비율의 기업 차이: 로지스틱 공포 ~ 기업 + 플랫폼, unit_id 군집. 쌍별 오즈비와 Cramér V."""
    neg = d[(d["in_analysis"] == "1") & (d["sentiment"] == "부정") & (d["emotion"] != "")]
    X = pd.get_dummies(neg[["company", "platform"]], dtype=float).drop(columns=["company_KT", "platform_YOUTUBE"])
    f = cluster_logit((neg["emotion"] == "불안과 공포").astype(float).to_numpy(), X, neg["unit_id"].to_numpy())
    wald = f.wald_test("company_LOTTECARD = 0, company_COUPANG = 0", scalar=True)
    tab = pd.crosstab(neg["company"], neg["emotion"])
    chi2 = stats.chi2_contingency(tab)[0]
    v = float(np.sqrt(chi2 / (tab.to_numpy().sum() * (min(tab.shape) - 1))))
    rows = []
    for a_, b_ in [("LOTTECARD", "KT"), ("COUPANG", "KT"), ("COUPANG", "LOTTECARD")]:
        ca = f.params.get(f"company_{a_}", 0.0)
        cb = f.params.get(f"company_{b_}", 0.0)
        if b_ == "KT":
            p, lo, hi = f.pvalues[f"company_{a_}"], *f.conf_int().loc[f"company_{a_}"]
        else:
            tt = f.t_test(f"company_{a_} - company_{b_} = 0")
            p, (lo, hi) = float(tt.pvalue), tt.conf_int()[0]
        rows.append({"contrast": f"{CO_KO[a_]} vs {CO_KO[b_]}", "odds_ratio": float(np.exp(ca - cb)),
                     "or_ci_lo": float(np.exp(lo)), "or_ci_hi": float(np.exp(hi)), "p": float(p)})
    t = pd.DataFrame(rows)
    t["p_bh"] = multipletests(t["p"], method="fdr_bh")[1]
    for co in CO_ORDER:
        t[f"fear_share_{co}"] = float((neg.loc[neg["company"] == co, "emotion"] == "불안과 공포").mean())
    t["wald_p_company"] = float(wald.pvalue)
    t["cramers_v"] = v
    return t


def rq3(d: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """RQ3. 뒤 사고 D0 전후 7일, 앞선 기업 글의 neg_share와 뒤 기업 언급 비율 변화(글 단위 로지스틱, unit_id 군집),
    언급량 변화(일별 글 수 포아송, HAC). 롯데카드-KT 쌍(5일 차이)은 공통 15와 같이 해석에서 뺀다."""
    lab = d[d["label_ok"] == "1"].assign(dn=lambda x: pd.to_numeric(x["d_n"]).astype(int))
    rows = []
    for later in CO_ORDER:
        for earlier in CO_ORDER:
            if earlier == later or d0(earlier) >= d0(later):
                continue
            e = (d0(later) - d0(earlier)).days
            w = lab[(lab["company"] == earlier) & lab["dn"].between(e - 7, e + 6)]
            post = (w["dn"] >= e).astype(float).to_numpy()
            row = {"earlier": earlier, "later": later, "e": e, "n_pre": int((post == 0).sum()), "n_post": int((post == 1).sum())}
            for name, y in [("neg", (w["sentiment"] == "부정")), ("co_mention", w["co_mention"].str.contains(later))]:
                y = y.astype(float).to_numpy()
                row.update({f"{name}_pre": y[post == 0].mean(), f"{name}_post": y[post == 1].mean()})
                if min(y[post == 0].sum(), y[post == 1].sum()) == 0:
                    # 한쪽이 0건이면 로지스틱이 수렴하지 않는다. Fisher 정확 검정(군집 미반영)으로 대신하고 표시한다.
                    tab = [[y[post == 0].sum(), (post == 0).sum() - y[post == 0].sum()],
                           [y[post == 1].sum(), (post == 1).sum() - y[post == 1].sum()]]
                    row.update({f"{name}_or": np.nan, f"{name}_p": float(stats.fisher_exact(tab)[1]),
                                f"{name}_method": "Fisher (한쪽 0건)"})
                else:
                    f = cluster_logit(y, pd.DataFrame({"post": post}), w["unit_id"].to_numpy())
                    row.update({f"{name}_or": float(np.exp(f.params["post"])), f"{name}_p": float(f.pvalues["post"]),
                                f"{name}_method": "군집 로지스틱"})
            day = daily[(daily["company"] == earlier) & (daily["platform"] == "ALL") & daily["d_n"].between(e - 7, e + 6)]
            Xd = sm.add_constant(pd.DataFrame({"post": (day["d_n"] >= e).astype(float).to_numpy()}))
            pf = sm.GLM(day["n_labeled"].to_numpy(), Xd, family=sm.families.Poisson()).fit(
                cov_type="HAC", cov_kwds={"maxlags": 2}, scale="X2")
            row.update({"mentions_pre": day.loc[day["d_n"] < e, "n_labeled"].mean(),
                        "mentions_post": day.loc[day["d_n"] >= e, "n_labeled"].mean(),
                        "mentions_rr": float(np.exp(pf.params["post"])), "mentions_p": float(pf.pvalues["post"])})
            rows.append(row)
    t = pd.DataFrame(rows)
    return bh(t, ["neg_p", "co_mention_p", "mentions_p"])


# ---------------------------------------------------------------- 가설 묶음과 판정

def run_bundle_tests(bw: pd.DataFrame, cand: pd.DataFrame, reps: int, boot: int, seed: int) -> pd.DataFrame:
    rebuild = bw["type_center"] == "재건 중심"
    defense = bw["type_center"] == "방어 중심"
    apol = bw["type_combo"] == "사과만"
    full = bw["type_combo"] == "사과+보상+시정"
    comp = bw["has_comp"] == 1
    late = bw["d_n"] >= 7
    kw = {"reps": reps, "boot": boot, "seed": seed}
    rows = [
        one_group(bw, cand, rebuild, "d7_neg_share", "-", "재건 중심 발표 뒤 부정 감소 (7일, neg_share)", "H1", True, **kw),
        one_group(bw, cand, apol, "d7_neg_share", "-", "사과만 담은 발표 뒤 부정 감소", "H1a", False, **kw),
        one_group(bw, cand, apol, "d7_apology_issue", "+", "사과만 담은 발표 뒤 사과 평가 쟁점 증가", "H1b", False, **kw),
        two_group(bw, full, apol, "d7_neg_share", "-", "사과+보상+시정 대 사과만, 부정 변화 차", "H2-조합", True, **kw),
        one_group(bw, cand, comp, "d7_comp", "+", "보상 발표 뒤 보상 쟁점 증가", "H2-쟁점", True, **kw),
        one_group(bw, cand, defense, "d7_anger", "+", "방어 중심 발표 뒤 분노 비율 증가", "H3-분노", True, **kw),
        one_group(bw, cand, defense, "d7_blame", "+", "방어 중심 발표 뒤 책임 추궁 증가", "H3-책임", True, **kw),
        one_group(bw, cand, defense & late, "d7_log_mentions", "+", "방어 중심 발표 뒤 언급량 증가 (D+7 이후)", "H4", True, **kw),
        # 보조 (Holm 대상 아님, 강건성)
        *[one_group(bw, cand, rebuild, f"d{k}_neg_share", "-", f"H1 변형: {k}일 창", "H1", False, **kw) for k in (3, 14)],
        one_group(bw, cand, rebuild, "d7_neg_ratio", "-", "H1 변형: neg_ratio", "H1", False, **kw),
        one_group(bw, cand, rebuild & late, "d7_neg_share", "-", "H1 변형: D+7 이후만", "H1", False, **kw),
        two_group(bw, (bw["has_comp"] + bw["has_corrective"]) > 0, apol, "d7_neg_share", "-",
                  "H2 변형: 보상이나 시정 포함 대 사과만", "H2-조합", False, **kw),
        two_group(bw, defense, rebuild, "d7_anger", "+", "H3 변형: 방어 대 재건, 분노 변화 차", "H3-분노", False, **kw),
        one_group(bw, cand, defense, "d7_log_mentions", "+", "H4 변형: 사고 초기 포함", "H4", False, **kw),
        two_group(bw, defense, rebuild, "d7_log_mentions", "+", "H4 변형: 방어 대 재건, 언급량 변화 차", "H4", False, **kw),
    ]
    return pd.DataFrame(rows)


def is_small(r: pd.Series) -> bool:
    """한 집단은 묶음 5개 미만, 두 집단은 작은 쪽 3개 미만이면 검정하지 않고 사례로 기술한다. H5는 기업 단위라 제외."""
    if r.get("hypothesis") == "H5":
        return False
    n = r.get("n", 0) or 0
    nb = r.get("n_b")
    return (n < MIN_BUNDLES) if pd.isna(nb) else (min(n, nb) < MIN_GROUP)


def verdict(r: pd.Series) -> str:
    """미리 정한 판정 규칙 (계획 문서 3절). 주 검정은 Holm 보정 p, 보조 검정은 보정 전 p로 판정한다."""
    if pd.isna(r.get("p_main")) or not r.get("n"):
        return "판정 불가 (해당 묶음 없음)"
    if is_small(r):
        return "표본 부족 (사례로만 기술)"
    if r.get("primary") and r.get("p_holm", np.nan) < ALPHA:
        return "지지"
    if r.get("p_main") < ALPHA:
        return "보정 전에만 유의 (약한 지지)" if r.get("primary") else "기대 방향 유의 (보정 없음)"
    if r.get("p_tost_excess", np.nan) < ALPHA:
        return "효과 없음과 동등 (|효과| < 범위)"
    if r.get("p_main_opposite", np.nan) < ALPHA:
        return "반대 방향"
    return "판단 불가 (증거 부족)"


# ---------------------------------------------------------------- 문서

def fmt(v: object, nd: int = 3) -> str:
    if v is None or v is pd.NA:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "예" if v else "아니오"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "-"
        if 0 < abs(v) < 0.001:
            return f"{v:.1e}"
        return f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, nd: int = 3) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v, nd) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def write_report(tag: str, info: dict, tests: pd.DataFrame, h5: pd.DataFrame, h5d: pd.DataFrame,
                 h5pf: pd.DataFrame, its_pooled: pd.DataFrame, bdoc: pd.DataFrame, rq1l: pd.DataFrame,
                 rq1i: pd.DataFrame, rq1d: pd.DataFrame, rq2t: pd.DataFrame, rq3t: pd.DataFrame) -> Path:
    prim = tests[tests["primary"]].copy()
    show = prim[["hypothesis", "test", "n", "n_b", "mean", "ci_lo", "ci_hi", "excess_mean", "p_main", "p_holm",
                 "p_tost_excess", "mde_excess", "effect", "verdict"]].rename(columns={
        "hypothesis": "가설", "test": "검정", "n": "묶음", "n_b": "비교 묶음", "mean": "평균 차이", "ci_lo": "95% 하한",
        "ci_hi": "95% 상한", "excess_mean": "위약 대비 초과", "p_main": "주 검정 p(한쪽)", "p_holm": "Holm p",
        "p_tost_excess": "TOST p", "mde_excess": "MDE", "effect": "효과크기", "verdict": "판정"})
    show["비교 묶음"] = show["비교 묶음"].astype("Int64")
    sec = tests[~tests["primary"]][["hypothesis", "test", "n", "n_b", "mean", "ci_lo", "ci_hi", "p_main", "p_sign",
                                    "p_wilcoxon_excess", "p_tost_excess", "verdict"]].rename(columns={
        "hypothesis": "가설", "test": "검정", "n": "묶음", "n_b": "비교 묶음", "mean": "평균 차이", "ci_lo": "95% 하한",
        "ci_hi": "95% 상한", "p_main": "p(한쪽)", "p_sign": "부호 검정 p", "p_wilcoxon_excess": "Wilcoxon(초과) p",
        "p_tost_excess": "TOST p", "verdict": "판정(보정 없음)"})
    sec["비교 묶음"] = sec["비교 묶음"].astype("Int64")
    lines = [
        f"# 가설별 통계적 검정 결과 ({tag})",
        "",
        f"`python research/sangun/stat_tests.py{info.get('cmd', '')}`가 만든 문서다 ({info['run_at']}). "
        "계획과 판정 규칙은 [sangun_stat_tests_plan.md](sangun_stat_tests_plan.md). 세부 CSV는 드라이브 "
        f"`analysis/stat_tests/{tag}/`.",
        "",
        f"- 입력: `{info['docs']}` (md5 {info['docs_md5'][:8]})" + (f", 라벨 교체 `{info['labels']}` (md5 {info['labels_md5'][:8]}, "
                                                                 f"{info['labels_info']['labels_rows']:,}행, 칸 {', '.join(info['labels_info']['labels_cols'])})"
                                                                 if info.get("labels") else ""),
        f"- 라벨링 글 {info['n_labeled']:,}건, 분석 대상 {info['n_analysis']:,}건, neg_share {info['neg_share']:.3f}. "
        f"순열 {info['reps']:,}회, 부트스트랩 {info['boot']:,}회, 시드 {info['seed']}.",
        *([f"- 확인: 다시 만든 일별 집계와 기존 `analysis/daily.csv`의 최대 차이 = {info['daily_check']:.0f} (0이면 같은 데이터)."]
          if info.get("daily_check") is not None else []),
        "",
        "## 1. 주 검정 (가설마다 하나, Holm 보정)",
        "",
        "주 검정은 **지역 위약 순열 검정**이다. 묶음의 평균 전후 차이를 같은 기업, 발표일 ±14일 안의 발표 없는 날에서 뽑은 차이의 "
        "평균 분포와 비교한다. 따라서 p는 '발표가 없던 날보다 기대 방향으로 더 움직였나'를 묻는다. H2 조합은 두 집단 순열 검정, "
        "H5는 기업별 블록 부트스트랩이다. Holm 보정은 표본이 충분한 주 검정들을 한 가족으로 묶었다(표본 부족인 H2 조합은 사례로만 기술하고 가족에서 뺐다). TOST는 위약 대비 초과 차이가 "
        "±범위(비율 5%p, 언급량 로그비 log 1.25) 안인지 보는 동등성 검정이고, MDE는 이 묶음 수로 검정력 80%를 내는 최소 효과다.",
        "",
        md(show),
        "",
        "효과크기: 한 집단은 위약 대비 초과 차이의 Hedges g, 두 집단은 Cliff δ, H5는 D(로그 잔존율 차).",
        "",
        "## 2. 보조 검정과 변형 (보정하지 않음, 강건성)",
        "",
        md(sec),
        "",
        "## 3. H5. 관심 감소와 평가 회복의 분리",
        "",
        "같은 초기 구간(언급량 7일 평균 정점까지 7일)과 나중 구간(D+91 ~ D+180)을 두 지표에 똑같이 쓴다. "
        "D = log(언급량 잔존율) − log(부정 잔존율). D < 0이면 언급량이 부정 비율보다 더 많이 줄었다. "
        "CI와 p는 날 단위 블록 부트스트랩. 주 검정 p는 세 기업 p의 최댓값(교집합-합집합 검정: 세 기업 모두에서 성립해야 지지).",
        "",
        md(h5[["company", "early_window", "mentions_drop_pct", "neg_drop_pct", "neg_drop_ci_lo", "neg_drop_ci_hi",
               "D", "D_ci_lo", "D_ci_hi", "p_D", "p_neg_declined"]].rename(columns={
            "company": "기업", "early_window": "초기 구간", "mentions_drop_pct": "언급량 감소(%)", "neg_drop_pct": "부정 감소(%)",
            "neg_drop_ci_lo": "부정 감소 하한", "neg_drop_ci_hi": "부정 감소 상한", "D": "D", "D_ci_lo": "D 하한",
            "D_ci_hi": "D 상한", "p_D": "p(D<0)", "p_neg_declined": "p(부정 감소)"}), 2),
        "",
        "부정 비율이 실제로 줄었는지 (글 단위 로지스틱, 같은 기사·영상·본글 군집 강건 표준오차):",
        "",
        md(h5d.rename(columns={"company": "기업", "odds_ratio_late": "나중/초기 오즈비", "or_ci_lo": "하한", "or_ci_hi": "상한",
                               "p_cluster": "p"}), 3),
        "",
        "플랫폼별 민감도 (기업 x 플랫폼 칸, D와 95% CI):",
        "",
        md(h5pf[["company", "platform", "mentions_drop_pct", "neg_drop_pct", "D", "D_ci_lo", "D_ci_hi", "p_D"]].rename(
            columns={"company": "기업", "platform": "플랫폼", "mentions_drop_pct": "언급량 감소(%)", "neg_drop_pct": "부정 감소(%)",
                     "p_D": "p(D<0)"}), 2),
        "",
        "## 4. 단절 시계열 수준 변화의 메타분석 (H1, H3 보조)",
        "",
        "묶음마다 전후 14일 일별 neg_share에 추세, 수준 변화, 기울기 변화, 요일을 넣은 WLS(HAC)를 적합하고, 수준 변화를 "
        "유형별로 DerSimonian-Laird 무작위효과로 합쳤다. 공통 15의 '유의한 묶음 수 세기'를 대체한다.",
        "",
        md(its_pooled.rename(columns={"type_center": "중심", "k": "묶음", "pooled_level": "합친 수준 변화", "ci_lo": "95% 하한",
                                      "ci_hi": "95% 상한"})),
        "",
        "## 5. 묶음별 전후 차이 (글 단위, 군집 강건)",
        "",
        "공통 15의 묶음별 두 비율 z검정은 같은 기사, 영상에 달린 댓글을 독립으로 보아 p가 지나치게 작다. 같은 비교를 "
        "unit_id 군집 강건 로지스틱으로 다시 하고, 34묶음에 BH 보정을 했다.",
        "",
        md(bdoc[["bundle_id", "type_center", "type_combo", "n_pre", "n_post", "units", "pre", "post", "diff",
                 "odds_ratio", "p_cluster", "p_bh"]].rename(columns={
            "bundle_id": "묶음", "type_center": "중심", "type_combo": "조합", "n_pre": "전 글", "n_post": "후 글",
            "units": "군집", "pre": "전 부정", "post": "후 부정", "diff": "차이", "odds_ratio": "오즈비", "p_cluster": "p",
            "p_bh": "BH p"})),
        "",
        "## 6. 탐색 질문",
        "",
        "### RQ1. 플랫폼",
        "",
        "neg_share의 플랫폼 차이 (로지스틱 부정 ~ 플랫폼 + 기업, unit_id 군집. 예측 확률은 기업 구성을 같게 맞춘 값):",
        "",
        md(rq1l[["n_docs", "clusters", "wald_chi2", "df", "p", *[f"pred_{p}" for p in PF_ORDER]]].rename(
            columns={"n_docs": "글", "clusters": "군집", "wald_chi2": "Wald χ²", "df": "자유도",
                     **{f"pred_{p}": PF_KO[p] for p in PF_ORDER}})),
        "",
        "쟁점 구성의 플랫폼 차이 (쟁점마다 같은 모형, 7개에 BH 보정):",
        "",
        md(rq1i[["outcome", *[f"share_{p}" for p in PF_ORDER], "wald_chi2", "p", "p_bh"]].assign(
            outcome=lambda x: x["outcome"].map(ISSUE_KO)).rename(columns={
                "outcome": "쟁점", "wald_chi2": "Wald χ²", "p_bh": "BH p", **{f"share_{p}": PF_KO[p] for p in PF_ORDER}})),
        "",
        "같은 발표에 대한 플랫폼별 반응 방향 (7일 neg_share 차이, 쌍별 Spearman, BH 보정):",
        "",
        md(rq1d.rename(columns={"pair": "플랫폼 쌍", "n_bundles": "묶음", "spearman": "Spearman ρ", "same_direction": "같은 방향 비율",
                                "p_bh": "BH p"})),
        "",
        "### RQ2. 유출 규모와 불안",
        "",
        "부정 글 중 '불안과 공포' 비율 (로지스틱 공포 ~ 기업 + 플랫폼, unit_id 군집). 기업이 3개라 '규모' 자체의 효과는 검정할 수 없고, "
        "가설 순서(쿠팡 > 롯데카드 > KT)와 맞는지만 본다. 감정 라벨 정확도가 낮아 참고용이다.",
        "",
        md(rq2t[["contrast", "odds_ratio", "or_ci_lo", "or_ci_hi", "p", "p_bh"]].rename(columns={
            "contrast": "비교", "odds_ratio": "오즈비", "or_ci_lo": "하한", "or_ci_hi": "상한", "p_bh": "BH p"})),
        "",
        "불안과 공포 비율: " + ", ".join(f"{CO_KO[c]} {rq2t[f'fear_share_{c}'].iloc[0]:.3f}" for c in CO_ORDER)
        + f". 기업 효과 Wald p = {fmt(rq2t['wald_p_company'].iloc[0])}, 기업 x 감정 Cramér V = {rq2t['cramers_v'].iloc[0]:.3f}.",
        "",
        "### RQ3. 후속 사고와 앞선 기업 여론",
        "",
        "neg_share와 뒤 기업 언급 비율은 글 단위 로지스틱(unit_id 군집), 언급량은 일별 포아송(과산포 보정, HAC). 9개 p에 BH 보정. "
        "롯데카드-KT 쌍은 두 사고가 5일 차이라 전이로 해석하지 않는다.",
        "",
        md(rq3t[["earlier", "later", "e", "neg_pre", "neg_post", "neg_or", "neg_p_bh", "co_mention_pre", "co_mention_post",
                 "co_mention_p_bh", "co_mention_method", "mentions_pre", "mentions_post", "mentions_rr", "mentions_p_bh"]].rename(columns={
            "earlier": "앞선 기업", "later": "뒤 사고", "e": "D+n", "neg_pre": "부정 전", "neg_post": "부정 후", "neg_or": "부정 오즈비",
            "neg_p_bh": "부정 BH p", "co_mention_pre": "뒤 기업 언급 전", "co_mention_post": "뒤 기업 언급 후",
            "co_mention_p_bh": "언급 BH p", "co_mention_method": "언급 검정", "mentions_pre": "하루 글 전", "mentions_post": "하루 글 후", "mentions_rr": "비율비",
            "mentions_p_bh": "글 수 BH p"})),
        "",
        "## 7. 기업 비교 명제",
        "",
        "기업이 3개라 순위상관의 가장 작은 양측 p가 0.33이다. 계획대로 검정하지 않고 사례 비교로 둔다.",
        "",
    ]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    p = DOCS_DIR / f"sangun_stat_tests_{tag}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 실행

def run(args: argparse.Namespace) -> None:
    docs_path = Path(args.docs) if args.docs else DATA / "processed" / "docs_labeled.csv"
    out = DATA / "analysis" / "stat_tests" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    print(f"읽는 중: {docs_path}")
    d = load_docs(docs_path)
    info = {"tag": args.tag, "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "docs": str(docs_path.name),
            "docs_md5": file_md5(docs_path), "reps": args.reps, "boot": args.boot, "seed": args.seed,
            "cmd": "".join(f" {a}" for a in sys.argv[1:])}
    if args.labels:
        lp = Path(args.labels)
        d, li = apply_labels(d, lp, args.missing)
        info.update({"labels": lp.name, "labels_md5": file_md5(lp), "labels_info": li})
    lab = d[d["label_ok"] == "1"]
    info.update({"n_labeled": int(len(lab)), "n_analysis": int((d["in_analysis"] == "1").sum()),
                 "neg_share": float((lab["sentiment"] == "부정").mean())})

    daily = daily_counts(d)
    if not args.labels and not args.docs:
        info["daily_check"] = validate_daily(daily)
    b = make_bundles()
    bw = bundle_windows(b, daily)
    cand = {k: placebo_days(b, daily, k) for k in (3, 7, 14)}
    cand_all = cand[7].merge(cand[3][["company", "d_n", "d3_neg_share"]], on=["company", "d_n"], how="left").merge(
        cand[14][["company", "d_n", "d14_neg_share"]], on=["company", "d_n"], how="left")
    print("발표 묶음 검정...")
    tests = run_bundle_tests(bw, cand_all, args.reps, args.boot, args.seed)

    print("H5...")
    h5 = h5_tests(daily, args.boot, args.seed)
    h5d = h5_doc_test(d, h5)
    h5pf = pd.concat([h5_tests(daily, args.boot, args.seed, pf) for pf in PF_ORDER], ignore_index=True)
    h5_row = {"hypothesis": "H5", "test": "언급량이 부정 비율보다 더 많이 줄었다 (세 기업 모두)", "metric": "D", "expected": "-",
              "primary": True, "design": "기업별 블록 부트스트랩, 교집합-합집합", "n": len(h5), "mean": h5["D"].mean(),
              "p_main": h5["p_D"].max() if len(h5) == 3 else np.nan, "effect": h5["D"].mean()}
    tests = pd.concat([tests, pd.DataFrame([h5_row])], ignore_index=True)

    tests["effect"] = np.where(tests["hypothesis"] == "H5", tests["effect"],
                               np.where(tests["n_b"].notna(), tests["cliffs_delta"], tests["hedges_g_excess"]))
    tests["small"] = [is_small(r) for _, r in tests.iterrows()]
    family = tests["primary"] & tests["p_main"].notna() & ~tests["small"]
    tests.loc[family, "p_holm"] = multipletests(tests.loc[family, "p_main"], method="holm")[1]
    tests["verdict"] = [verdict(r) for _, r in tests.iterrows()]

    print("단절 시계열, 글 단위, RQ...")
    its_per, its_pooled = its_meta(b, daily)
    bdoc = bundle_doc_tests(b, d)
    rq1l, rq1i = rq1_level(d)
    rq1d = rq1_direction(b, daily)
    rq2t = rq2(d)
    rq3t = rq3(d, daily)

    for name, df in [("daily", daily), ("bundles", bw), ("placebo_days7", cand[7]), ("tests", tests), ("h5", h5),
                     ("h5_doc", h5d), ("h5_platform", h5pf), ("its_bundles", its_per), ("its_pooled", its_pooled),
                     ("bundle_doc_tests", bdoc), ("rq1_level", rq1l), ("rq1_issues", rq1i), ("rq1_direction", rq1d),
                     ("rq2", rq2t), ("rq3", rq3t)]:
        df.to_csv(out / f"{name}.csv", index=False, encoding=ENC)
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    doc = write_report(args.tag, info, tests, h5, h5d, h5pf, its_pooled, bdoc, rq1l, rq1i, rq1d, rq2t, rq3t)
    print(f"저장: {out}, {doc}")
    print(tests.loc[tests["primary"], ["hypothesis", "n", "mean", "p_main", "p_holm", "p_tost_excess", "verdict"]].to_string())


def compare(a: str, b: str) -> None:
    """두 실행(예: base와 새 라벨)의 주 검정 판정을 나란히 놓는다 (피드백 1의 '라벨러를 바꿔도 결론이 같은가')."""
    root = DATA / "analysis" / "stat_tests"
    ta, tb = (pd.read_csv(root / t / "tests.csv", encoding=ENC) for t in (a, b))
    key = ["hypothesis", "test"]
    cols = ["n", "mean", "p_main", "p_holm", "verdict"]
    m = ta[key + cols].merge(tb[key + cols], on=key, how="outer", suffixes=(f"_{a}", f"_{b}"))
    m["같은 판정"] = m[f"verdict_{a}"] == m[f"verdict_{b}"]
    m["같은 방향"] = np.sign(m[f"mean_{a}"]) == np.sign(m[f"mean_{b}"])
    m.to_csv(root / f"compare_{a}_vs_{b}.csv", index=False, encoding=ENC)
    prim = m[m[key[1]].isin(ta.loc[ta["primary"], "test"])]
    lines = [f"# 판정 비교: {a} 대 {b}", "", f"주 검정 {len(prim)}개 중 판정이 같은 것 {int(prim['같은 판정'].sum())}개, "
             f"방향이 같은 것 {int(prim['같은 방향'].sum())}개.", "", "## 주 검정", "", md(prim), "", "## 전체", "", md(m), ""]
    p = DOCS_DIR / f"sangun_stat_tests_compare_{a}_vs_{b}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(f"저장: {p}")
    print(prim[key + [f"verdict_{a}", f"verdict_{b}", "같은 판정"]].to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", help="docs_labeled.csv 형식 파일 (기본: DATA/processed/docs_labeled.csv)")
    ap.add_argument("--labels", help="라벨만 바꿔 끼울 CSV (key 또는 company+doc_id, 라벨 칸)")
    ap.add_argument("--missing", choices=["keep", "drop"], default="keep",
                    help="새 라벨 파일에 없는 라벨링 대상 글: keep=기존 라벨, drop=라벨링 안 된 글로")
    ap.add_argument("--tag", default="base", help="결과 폴더와 문서 이름 (예: base, bert)")
    ap.add_argument("--reps", type=int, default=10000, help="순열 횟수")
    ap.add_argument("--boot", type=int, default=5000, help="부트스트랩 횟수")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"), help="두 실행의 판정 비교")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
