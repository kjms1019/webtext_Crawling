"""가은 연구(계보 E 플랫폼 비교, F 전이와 연쇄)에서 같이 쓰는 경로, 읽기, 부트스트랩.

공통 정의(in_analysis, neg_share, 발표 묶음)는 바꾸지 않는다. 바꾼 분석 대상은 새 이름(in_analysis_F)으로 만든다.
- 문서: DATA/processed/docs_labeled.csv
- 일별 집계: DATA/analysis/daily.csv (scripts/aggregate.py)
- 발표 묶음: DATA/analysis/hypotheses/bundles.csv (scripts/test_hypotheses.py)
- 정답 표본: DATA/labels/gold.csv
결과 CSV는 DATA/analysis/gaeun/, 그림은 research/gaeun/figures/.
"""
from __future__ import annotations

import re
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

OUT = DATA / "analysis" / "gaeun"
FIG = Path(__file__).resolve().parent / "figures"
CACHE = Path(__file__).resolve().parent / ".cache" / "docs_slim.pkl"  # *.pkl은 .gitignore로 막힌다
ENC = CONFIG["encoding"]
CO_ORDER = ["KT", "LOTTECARD", "COUPANG"]
CO_KO = {"KT": "KT", "LOTTECARD": "롯데카드", "COUPANG": "쿠팡", "ALL": "합계"}
PF_ORDER = ["NNEWS", "BOBAE", "YOUTUBE", "BLOG"]
PF_KO = {"NNEWS": "뉴스 댓글", "BLOG": "블로그", "BOBAE": "보배드림", "YOUTUBE": "유튜브", "ALL": "합계"}
ISSUES = ["blame", "comp", "fear", "churn", "lawsuit", "apology", "external"]
ISSUE_KO = {"blame": "책임 추궁", "comp": "보상", "fear": "불안과 2차 피해", "churn": "이탈",
            "lawsuit": "소송", "apology": "사과 평가", "external": "외부 비난"}
ISSUE_GOLD = {"blame": "책임 추궁", "comp": "보상", "fear": "불안과 2차 피해", "churn": "이탈",
              "lawsuit": "소송", "apology": "사과 평가", "external": "외부 비난"}
MIN_N = 30  # 공통 스크립트와 같은 값
SEED = 20261207
B = 2000  # 부트스트랩 반복

# 계보 F의 비난 대상 사전. 결과를 보기 전에 고정했다 (2026-12-07). 정밀도 확인은 f_spillover.py의 check_dict.
DICTS = {
    "kw_gov": r"정부|정권|대통령|국회|국정감사|국감|청문회|의원|개인정보위|개보위|과기정통부|과기부|방통위|금융위|금감원|금융당국|공정위|규제",
    "kw_industry": r"업계|대기업|기업들|회사들|통신사들|통신3사|통신 3사|이통사|이통3사|카드사들|금융권|국내 기업|한국 기업|우리나라 기업|플랫폼 기업",
    "kw_serial": r"또 털|또털|또 유출|연달아|연이어|잇따|줄줄이|릴레이|도미노|이번엔|이번에는|다음은|다음 차례|돌아가면서|한두 번|한두번",
    # 사후 수정판 (정밀도 확인 뒤, 2026-12-07). 고정판의 주된 오탐을 뺐다: 업계는 '대기업'(쿠팡 자체를 가리킴),
    # '국내/한국/우리나라 기업'(쿠팡 옹호), 연쇄는 '이번엔'(같은 기업 안의 다음 조치). 민감도 확인용으로만 쓴다.
    "kw_industry2": r"기업들|회사들|통신사들|통신3사|통신 3사|이통사들|이통3사|카드사들|금융권|업계 전체|업계 전반|안 털린 곳|안털린 곳|다 털렸|다 털리",
    "kw_serial2": r"또 털|또털|또 유출|또 뚫|연달아|줄줄이|릴레이|도미노|다음은|다음 차례|돌아가면서|한두 번|한두번|번째 유출|번째 해킹|잇따른 (?:유출|해킹)|연이은 (?:유출|해킹)|연쇄",
}
SLIM_COLS = ["doc_id", "platform", "company", "doc_type", "unit_id", "d_n", "in_window", "topic_flag", "relevant",
             "dup_of", "label_ok", "llm_relevant", "sentiment", "in_analysis", "co_mention", "mentions_skt"] + \
            [f"issue_{i}" for i in ISSUES]


def setup_fonts() -> None:
    """한글 글꼴. 윈도우는 맑은 고딕, 맥은 AppleGothic."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_docs() -> pd.DataFrame:
    """docs_labeled.csv에서 필요한 칸과 사전 표시(kw_*)만 남긴다 (원문은 캐시에 넣지 않는다).
    처음 한 번만 CSV를 읽고 캐시한다. 사전을 바꾸면 캐시를 지운다."""
    src = DATA / "processed" / "docs_labeled.csv"
    if CACHE.exists() and CACHE.stat().st_mtime > src.stat().st_mtime:
        d = pd.read_pickle(CACHE)
        if set(SLIM_COLS) <= set(d.columns) and d.attrs.get("dicts") == DICTS:
            return d
    d = pd.read_csv(src, dtype=str, keep_default_na=False, encoding=ENC, usecols=SLIM_COLS + ["title", "text"])
    body = (d["title"] + " " + d["text"]).str.replace(r"\s+", " ", regex=True)
    for k, pat in DICTS.items():
        d[k] = body.str.contains(pat, regex=True).astype(int)
    d = d.drop(columns=["title", "text"])
    d["d_n"] = pd.to_numeric(d["d_n"], errors="coerce")
    for c in ["label_ok", "in_analysis", "mentions_skt"] + [f"issue_{i}" for i in ISSUES]:
        d[c] = (d[c] == "1").astype(int)
    d["neg"] = (d["sentiment"] == "부정").astype(int)
    d.attrs["dicts"] = DICTS
    CACHE.parent.mkdir(exist_ok=True)
    d.to_pickle(CACHE)
    return d


def load_texts(ids: pd.DataFrame) -> pd.DataFrame:
    """사전 정밀도 확인용. (company, doc_id) 목록의 원문만 읽는다."""
    src = DATA / "processed" / "docs_labeled.csv"
    t = pd.read_csv(src, dtype=str, keep_default_na=False, encoding=ENC,
                    usecols=["company", "doc_id", "title", "text"])
    return ids.merge(t, on=["company", "doc_id"], how="left")


def load_daily() -> pd.DataFrame:
    return pd.read_csv(DATA / "analysis" / "daily.csv", encoding=ENC)


def load_bundles() -> pd.DataFrame:
    b = pd.read_csv(DATA / "analysis" / "hypotheses" / "bundles.csv", encoding=ENC)
    b["d_n"] = b["d_n"].astype(int)
    return b


def load_gold() -> pd.DataFrame:
    return pd.read_csv(DATA / "labels" / "gold.csv", dtype=str, keep_default_na=False, encoding=ENC)


def cluster_boot(df: pd.DataFrame, num: str, den: str | None = None, cluster: str = "unit_id",
                 reps: int = B, seed: int = SEED) -> tuple[float, float, float]:
    """비율 sum(num)/sum(den)의 군집 부트스트랩 95% 구간. 군집(기사, 영상, 본글)마다 포아송(1) 가중치를 준다.
    den이 없으면 행 수가 분모다. 같은 기사의 댓글끼리 닮았으므로 행 단위보다 구간이 넓다."""
    g = df.groupby(cluster).agg(k=(num, "sum"), n=(den, "sum") if den else (num, "size"))
    k, n = g["k"].to_numpy(float), g["n"].to_numpy(float)
    if n.sum() == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    est = k.sum() / n.sum()
    draws = np.empty(reps)
    for s in range(0, reps, 200):
        w = rng.poisson(1.0, size=(min(200, reps - s), len(k)))
        draws[s:s + len(w)] = (w @ k) / np.maximum(w @ n, 1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return est, lo, hi


def cluster_boot_diff(a: pd.DataFrame, b: pd.DataFrame, num: str, cluster: str = "unit_id",
                      reps: int = B, seed: int = SEED) -> tuple[float, float, float]:
    """두 집단 비율 차이(a - b)의 군집 부트스트랩 95% 구간. 두 집단을 따로 다시 뽑는다."""
    def draws(df: pd.DataFrame, sd: int) -> np.ndarray:
        g = df.groupby(cluster)[num].agg(["sum", "size"])
        k, n = g["sum"].to_numpy(float), g["size"].to_numpy(float)
        rng = np.random.default_rng(sd)
        out = np.empty(reps)
        for s in range(0, reps, 200):
            w = rng.poisson(1.0, size=(min(200, reps - s), len(k)))
            out[s:s + len(w)] = (w @ k) / np.maximum(w @ n, 1)
        return out
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    est = a[num].mean() - b[num].mean()
    dd = draws(a, seed) - draws(b, seed + 1)
    lo, hi = np.percentile(dd, [2.5, 97.5])
    return est, lo, hi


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
    print(f"저장: analysis/gaeun/{name}.csv ({len(df):,}행)")


def safe_name(s: str) -> str:
    return re.sub(r"[^\w-]", "_", s)
