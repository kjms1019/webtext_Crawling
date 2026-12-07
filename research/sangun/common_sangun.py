"""상운 연구(계보 A, B)에서 같이 쓰는 경로, 읽기, 발표 전후 차이 계산.

공통 정의(in_analysis, neg_share, 발표 묶음)는 바꾸지 않고 공통 결과 파일을 읽어서 쓴다.
- 발표 묶음: DATA/analysis/hypotheses/bundles.csv (scripts/test_hypotheses.py가 만든 것)
- 일별 집계: DATA/analysis/daily.csv (scripts/aggregate.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.schema import CONFIG, DATA, d0  # noqa: E402,F401

OUT = DATA / "analysis" / "sangun"
FIG = Path(__file__).resolve().parent / "figures"
CACHE = Path(__file__).resolve().parent / ".cache" / "docs_slim.pkl"  # *.pkl은 .gitignore로 막힌다
ENC = CONFIG["encoding"]
CO_ORDER = ["KT", "LOTTECARD", "COUPANG"]
CO_KO = {"KT": "KT", "LOTTECARD": "롯데카드", "COUPANG": "쿠팡"}
PF_ORDER = ["NNEWS", "BLOG", "BOBAE", "YOUTUBE"]
PF_KO = {"NNEWS": "뉴스 댓글", "BLOG": "블로그", "BOBAE": "보배드림", "YOUTUBE": "유튜브", "ALL": "합계"}
DAYS = np.arange(-14, 181)
MIN_N = 30  # 공통 스크립트와 같은 값: 전후 한쪽 라벨링 글이 이보다 적으면 차이를 비운다
SEED = 20261207
SLIM_COLS = ["doc_id", "platform", "company", "doc_type", "unit_id", "d_n", "topic_flag", "relevant", "is_ad",
             "dup_of", "label_ok", "llm_relevant", "sentiment", "in_analysis", "title", "src_title"]


def setup_fonts() -> None:
    """한글 글꼴. 윈도우는 맑은 고딕, 맥은 AppleGothic."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_docs() -> pd.DataFrame:
    """docs_labeled.csv에서 분석에 필요한 칸만 읽는다 (원문 제외). 처음 한 번만 CSV를 읽고 캐시한다."""
    src = DATA / "processed" / "docs_labeled.csv"
    if CACHE.exists() and CACHE.stat().st_mtime > src.stat().st_mtime:
        d = pd.read_pickle(CACHE)
        if set(SLIM_COLS) <= set(d.columns):
            return d
    d = pd.read_csv(src, dtype=str, keep_default_na=False, encoding=ENC, usecols=SLIM_COLS)
    d["d_n"] = pd.to_numeric(d["d_n"], errors="coerce")
    CACHE.parent.mkdir(exist_ok=True)
    d.to_pickle(CACHE)
    return d


def load_daily() -> pd.DataFrame:
    return pd.read_csv(DATA / "analysis" / "daily.csv", encoding=ENC)


def load_bundles() -> pd.DataFrame:
    b = pd.read_csv(DATA / "analysis" / "hypotheses" / "bundles.csv", encoding=ENC)
    b["d_n"] = b["d_n"].astype(int)
    return b


def load_external() -> pd.DataFrame:
    """외부 사건. company가 ALL이면 세 기업 모두에 붙이고, 기업마다 d_n을 계산한다."""
    x = pd.read_csv(DATA / "events" / "external_events.csv", encoding=ENC)
    rows = []
    for _, r in x.iterrows():
        for co in (CO_ORDER if r["company"] == "ALL" else [r["company"]]):
            rows.append({**r.to_dict(), "company": co,
                         "d_n": (pd.Timestamp(r["date"]) - pd.Timestamp(d0(co))).days})
    return pd.DataFrame(rows)


def window_sums(day: pd.DataFrame, cols: list[str], k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """d_n마다 전 k일 [e-k, e-1]과 후 k일 [e, e+k-1]의 합. day는 빈 날 없이 d_n 순서여야 한다."""
    s = day.set_index("d_n")[cols].sort_index()
    pre = s.rolling(k).sum().shift(1)
    post = s.iloc[::-1].rolling(k).sum().iloc[::-1]
    return pre, post


def deltas(day: pd.DataFrame, k: int = 7) -> pd.DataFrame:
    """한 기업 x 플랫폼의 일별 합계로 모든 날의 전후 k일 차이를 만든다 (공통 스크립트와 같은 정의).
    neg_share = n_neg / n_labeled, log_mentions = log((후 평균 + 1) / (전 평균 + 1))."""
    cols = ["n_labeled", "n_neg", "n_docs"]
    pre, post = window_sums(day, cols, k)
    ok = (pre["n_labeled"] >= MIN_N) & (post["n_labeled"] >= MIN_N)
    out = pd.DataFrame({
        "pre_n": pre["n_labeled"], "post_n": post["n_labeled"],
        "pre_neg_share": pre["n_neg"] / pre["n_labeled"],
        "d_neg_share": post["n_neg"] / post["n_labeled"] - pre["n_neg"] / pre["n_labeled"],
        "d_neg_ratio": post["n_neg"] / post["n_docs"] - pre["n_neg"] / pre["n_docs"],
        "d_log_mentions": np.log((post["n_labeled"] / k + 1) / (pre["n_labeled"] / k + 1)),
    })
    out.loc[~ok, ["d_neg_share", "d_neg_ratio", "d_log_mentions"]] = np.nan
    return out.reset_index()


def local_placebo(bundles: pd.DataFrame, cand: pd.DataFrame, metric: str, mask: pd.Series,
                  radius: int = 14, reps: int = 10000) -> dict:
    """발표 묶음 집합(mask)의 평균 차이를 '같은 기업, 발표일 ±radius일 안의 발표 없는 날'의 차이와 비교한다.
    묶음마다 후보 날 하나씩 뽑아 평균을 내는 일을 reps번 해서 위약(placebo) 분포를 만든다.
    시기마다 여론이 원래 움직이는 흐름(사고 초기의 자연 감소 등)을 걷어 내기 위한 비교다."""
    rng = np.random.default_rng(SEED)
    b = bundles[mask & bundles[metric].notna()]
    bdays = bundles.groupby("company")["d_n"].apply(set).to_dict()
    pools = []
    for _, r in b.iterrows():
        c = cand[(cand["company"] == r["company"]) & ((cand["d_n"] - r["d_n"]).abs() <= radius)
                 & ~cand["d_n"].isin(bdays[r["company"]]) & cand[metric].notna()]
        pools.append(c[metric].to_numpy())
    keep = [i for i, p in enumerate(pools) if len(p)]
    if not keep:
        return {"n": 0}
    obs = b[metric].to_numpy()[keep]
    draws = np.column_stack([rng.choice(pools[i], reps) for i in keep]).mean(axis=1)
    return {"n": len(keep), "obs_mean": obs.mean(), "placebo_mean": draws.mean(),
            "excess": obs.mean() - draws.mean(),
            "placebo_lo": np.percentile(draws, 2.5), "placebo_hi": np.percentile(draws, 97.5),
            "p_lower": float((draws <= obs.mean()).mean()), "p_higher": float((draws >= obs.mean()).mean())}


def md(df: pd.DataFrame, nd: int = 3) -> str:
    """노트에 붙일 마크다운 표."""
    def f(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else f"{v:.{nd}f}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False))


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding=ENC)
    print(f"저장: analysis/sangun/{name}.csv ({len(df):,}행)")
