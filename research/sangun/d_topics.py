"""계보 D. 토픽과 쟁점 탐색 (상운). 14 문서 D의 전처리 변경을 적용한다.

전처리
- 대상: 공통 분석 대상(in_analysis=1). 원문 전체를 쓴다 (LLM 입력처럼 자르지 않음).
- 거의 중복: 기업 안에서 공백, 기호를 지운 정규화 원문이 같은 글은 첫 글만 남긴다 (매크로 댓글, 복사 문구).
- 형태소: kiwipiepy로 일반명사(NNG), 고유명사(NNP), 외국어(SL, 예 USIM)를 뽑고 두 글자 이상만 남긴다.
- 불용어: describe_data.py의 STOP + 기업명 + 모든 글에 나오는 사고어 + 일반어 (아래 STOP_D, 미리 고정).
- 문서 단위: 기사, 영상, 본글 하나(company, platform, unit_id)의 글을 묶어 한 문서로 만든다. 블로그는 글 하나가 문서.
  단어는 문서 안 있음/없음(binary)으로 세어 긴 글과 댓글 많은 영상이 토픽을 지배하지 않게 한다.
  플랫폼 편향을 줄이려고 기업 x 플랫폼마다 문서를 최대 CAP개 뽑아 모형을 학습하고, 모든 문서에 토픽 비중을 추정한다.

분석
D1 토픽 수 선택: K = 6, 8, 10, 12, 15로 LDA를 맞추고 상위 10단어의 NPMI 응집도로 고른다.
D2 민감도 (Denny & Spirling 2018): 같은 K에서 시드 3개, 이웃 K, NMF, 댓글 하나 단위 문서와 토픽을 짝지어
   (헝가리안 매칭, 단어 분포 코사인) 주요 토픽이 유지되는지 본다.
D3 토픽 비중: 기업 x 시기, 기업 x 플랫폼. 비중은 문서 안 글 수로 가중한 평균 토픽 비율이다.
D4 쟁점 사전과 비교: 문서별 토픽 비율과 LLM 쟁점 비율(issue_*)의 Spearman 상관. 쟁점 7개가 놓친 주제를 찾는다.
D5 시기별 핵심 키워드 (01 문서 여론 지표): 기업마다 발표 묶음 사이 구간의 문서 빈도 상위 20 명사와,
   다른 구간 대비 두드러진 단어(로그 오즈비, 정보적 디리클레 사전분포 z점수).

입력: DATA/processed/docs_labeled.csv, DATA/analysis/hypotheses/bundles.csv
출력: DATA/analysis/sangun/d_*.csv, research/sangun/figures/d_*.png

    python research/sangun/d_topics.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from common_sangun import (CO_KO, CO_ORDER, DATA, ENC, FIG, PF_KO, PF_ORDER, SEED, load_bundles, md, plt, save,
                           setup_fonts)

TOK_CACHE = Path(__file__).resolve().parent / ".cache" / "d_tokens.pkl"
KS = [6, 8, 10, 12, 15]
CAP = 1500  # 기업 x 플랫폼마다 학습 문서 상한
ISSUES = ["issue_blame", "issue_comp", "issue_fear", "issue_churn", "issue_lawsuit", "issue_apology", "issue_external"]
PHASES = [(-14, -1, "D-14 ~ D-1"), (0, 7, "D0 ~ D+7"), (8, 30, "D+8 ~ D+30"), (31, 90, "D+31 ~ D+90"),
          (91, 180, "D+91 ~ D+180")]
STOP_D = {
    # describe_data.py의 STOP
    "쿠팡", "KT", "롯데", "카드", "롯데카드", "케이티", "것", "수", "거", "등", "때", "더", "이", "그", "저", "안",
    "말", "좀", "뭐", "왜", "진짜", "정말", "너무", "그냥", "지금", "이번", "우리", "사람", "생각", "때문",
    # 기업명과 모든 글에 나오는 사고어
    "kt", "Kt", "쿠팡이", "롯데카드사", "해킹", "유출", "개인", "정보", "개인정보", "사고", "사건", "회사", "기업",
    # 일반어 (주제 구분에 쓸모없는 말)
    "기사", "영상", "뉴스", "댓글", "오늘", "정도", "문제", "이거", "대한", "관련", "경우", "하나", "자기", "얘기",
    "이유", "사실", "그거", "저거", "누구", "무슨", "이상", "부분", "내용", "상황", "방법", "다음", "시간", "처음",
    "요즘", "가지", "자체", "건가", "이건", "뭔가", "모두", "여기", "거기", "나라", "세상", "일단", "포스팅", "블로그",
    "확인", "사용", "이용", "고객", "회원", "서비스", "결과", "발표", "입장", "현재", "이후", "최근", "당시",
}


# ---------- 전처리 ----------

def load_texts() -> pd.DataFrame:
    d = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False, encoding=ENC,
                    usecols=["company", "doc_id", "platform", "doc_type", "unit_id", "d_n", "title", "text",
                             "in_analysis", *ISSUES])
    d = d[d["in_analysis"] == "1"].copy()
    d["d_n"] = d["d_n"].astype(int)
    post = (d["platform"] == "BLOG") | (d["doc_type"] == "post")
    d["body"] = np.where(post, d["title"] + " " + d["text"], d["text"])
    norm = d["body"].str.replace(r"[^0-9A-Za-z가-힣]", "", regex=True)
    d["near_dup"] = d.assign(n=norm).duplicated(["company", "n"])
    return d


def tokenize(d: pd.DataFrame) -> pd.Series:
    """명사 토큰 (공백으로 이은 문자열). 처음 한 번 계산해 캐시한다."""
    if TOK_CACHE.exists():
        c = pd.read_pickle(TOK_CACHE)
        if len(c) == len(d) and (c.index == d.index).all():
            return c
    from kiwipiepy import Kiwi
    kiwi = Kiwi(num_workers=4)
    keep = {"NNG", "NNP", "SL"}
    out = []
    for toks in kiwi.tokenize(d["body"].str.slice(0, 20000).tolist()):
        w = [t.form for t in toks if t.tag in keep and len(t.form) >= 2]
        out.append(" ".join(x for x in w if x not in STOP_D and x.upper() != "KT"))
    s = pd.Series(out, index=d.index)
    TOK_CACHE.parent.mkdir(exist_ok=True)
    s.to_pickle(TOK_CACHE)
    return s


def make_units(d: pd.DataFrame) -> pd.DataFrame:
    """문서 단위: (company, platform, unit_id). 블로그는 글 하나 = unit."""
    d = d[~d["near_dup"]].copy()
    d["unit"] = np.where(d["platform"] == "BLOG", d["doc_id"], d["unit_id"])
    g = d.groupby(["company", "platform", "unit"], sort=False)
    u = g.agg(tokens=("tokens", " ".join), n_docs=("doc_id", "size"), d_n=("d_n", "median"),
              **{c: (c, lambda s: (s == "1").mean()) for c in ISSUES}).reset_index()
    u["n_tok"] = u["tokens"].str.split().str.len()
    return u[u["n_tok"] >= 5].reset_index(drop=True)


# ---------- 모형 ----------

def npmi(X: np.ndarray, top: np.ndarray) -> float:
    """상위 단어 쌍의 평균 NPMI (문서 안 동시 출현, X는 binary 문서 x 단어)."""
    n = X.shape[0]
    sub = (X[:, top] > 0).astype(np.float32)
    p = sub.mean(0)
    co = (sub.T @ sub) / n
    vals = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            if co[i, j] > 0:
                vals.append(np.log(co[i, j] / (p[i] * p[j])) / -np.log(co[i, j]))
            else:
                vals.append(-1.0)
    return float(np.mean(vals))


def fit_lda(X, k: int, seed: int = SEED) -> LatentDirichletAllocation:
    return LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=30, random_state=seed,
                                     doc_topic_prior=0.1, topic_word_prior=0.01, n_jobs=-1).fit(X)


def topic_words(comp: np.ndarray, vocab: np.ndarray, n: int = 10) -> list[list[str]]:
    return [list(vocab[np.argsort(-c)[:n]]) for c in comp]


def match(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """두 모형의 토픽-단어 분포를 코사인으로 짝지어(헝가리안) a의 토픽마다 짝의 유사도를 낸다."""
    na = a / np.linalg.norm(a, axis=1, keepdims=True)
    nb = b / np.linalg.norm(b, axis=1, keepdims=True)
    sim = na @ nb.T
    r, c = linear_sum_assignment(-sim)
    out = np.zeros(len(a))
    out[r] = sim[r, c]
    return out


def sample_train(u: pd.DataFrame) -> pd.Index:
    rng = np.random.default_rng(SEED)
    idx = []
    for _, g in u.groupby(["company", "platform"]):
        idx += list(rng.choice(g.index, min(CAP, len(g)), replace=False))
    return pd.Index(sorted(idx))


# ---------- 시기별 핵심 키워드 ----------

def log_odds(counts_i: np.ndarray, counts_j: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """정보적 디리클레 사전분포 로그 오즈비 z점수 (i 대 나머지 j)."""
    a0, ni, nj = prior.sum(), counts_i.sum(), counts_j.sum()
    li = np.log((counts_i + prior) / (ni + a0 - counts_i - prior))
    lj = np.log((counts_j + prior) / (nj + a0 - counts_j - prior))
    var = 1 / (counts_i + prior) + 1 / (counts_j + prior)
    return (li - lj) / np.sqrt(var)


def period_keywords(d: pd.DataFrame, bundles: pd.DataFrame) -> pd.DataFrame:
    """기업마다 발표 묶음 사이 구간(묶음일 ~ 다음 묶음 전날)의 문서 빈도 상위 20 명사와 두드러진 단어 10개.
    글 단위(댓글 하나, 블로그 글 하나)의 있음/없음으로 센다."""
    rows = []
    for co in CO_ORDER:
        x = d[(d["company"] == co) & ~d["near_dup"]]
        cuts = sorted(set([-14] + bundles.loc[bundles["company"] == co, "d_n"].tolist()))
        bounds = list(zip(cuts, cuts[1:] + [181]))
        cv = CountVectorizer(analyzer=str.split, binary=True, min_df=5)
        X = cv.fit_transform(x["tokens"])
        vocab = np.array(cv.get_feature_names_out())
        total = np.asarray(X.sum(0)).ravel().astype(float)
        prior = total / total.sum() * 500
        for lo, hi in bounds:
            m = ((x["d_n"] >= lo) & (x["d_n"] < hi)).to_numpy()
            if m.sum() < 50:
                continue
            ci = np.asarray(X[m].sum(0)).ravel().astype(float)
            z = log_odds(ci, total - ci, prior)
            top = np.argsort(-ci)[:20]
            dist = [i for i in np.argsort(-z) if ci[i] >= 10][:10]
            b = bundles[(bundles["company"] == co) & (bundles["d_n"] == lo)]
            rows.append({"company": co, "from_d_n": lo, "to_d_n": hi - 1, "n_docs": int(m.sum()),
                         "bundle": b["events"].iloc[0] if len(b) else "(사고 전후 시작)",
                         "top20_df": " ".join(f"{vocab[i]}({ci[i] / m.sum():.2f})" for i in top),
                         "distinctive10": " ".join(f"{vocab[i]}({z[i]:.0f})" for i in dist)})
    return pd.DataFrame(rows)


# ---------- 그림 ----------

def fig_prevalence(prev: pd.DataFrame, labels: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    cmap = plt.get_cmap("tab20")
    for ax, co in zip(axes, CO_ORDER):
        p = prev[prev["company"] == co].set_index("phase")
        cols = [c for c in p.columns if c.startswith("T")]
        bottom = np.zeros(len(p))
        for i, c in enumerate(cols):
            ax.bar(range(len(p)), p[c], bottom=bottom, color=cmap(i), label=labels[c])
            bottom += p[c].to_numpy()
        ax.set_xticks(range(len(p)), p.index, rotation=30, fontsize=8)
        ax.set_title(f"{CO_KO[co]}: 시기별 토픽 비중")
    axes[-1].legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "d_topic_phase.png", dpi=150)
    plt.close(fig)


def main() -> None:
    setup_fonts()
    FIG.mkdir(exist_ok=True)
    d = load_texts()
    d["tokens"] = tokenize(d)
    print(f"분석 대상 {len(d):,}건, 거의 중복 제외 {int(d['near_dup'].sum()):,}건")
    u = make_units(d)
    print("문서 단위:", u.groupby(["company", "platform"]).size().to_dict())

    cv = CountVectorizer(analyzer=str.split, binary=True, min_df=10, max_df=0.4)
    X = cv.fit_transform(u["tokens"])
    vocab = np.array(cv.get_feature_names_out())
    tr = sample_train(u)
    Xt = X[tr]
    Xd = Xt.toarray()
    print(f"어휘 {len(vocab):,}개, 학습 문서 {len(tr):,}개")

    # D1 토픽 수
    models, krows = {}, []
    for k in KS:
        m = fit_lda(Xt, k)
        models[k] = m
        coh = [npmi(Xd, np.argsort(-c)[:10]) for c in m.components_]
        krows.append({"K": k, "npmi_mean": np.mean(coh), "npmi_min": np.min(coh), "perplexity": m.perplexity(Xt)})
        print(f"K={k} NPMI {np.mean(coh):.3f}")
    kt = pd.DataFrame(krows)
    K = int(kt.loc[kt["npmi_mean"].idxmax(), "K"])
    best = models[K]

    # D2 민감도
    sens = []
    for s in (1, 2, 3):
        sens.append(("시드 " + str(s), match(best.components_, fit_lda(Xt, K, SEED + s).components_)))
    for k2 in (K - 2, K + 2):
        if k2 in models:
            mm = models[k2].components_
            na = best.components_ / np.linalg.norm(best.components_, axis=1, keepdims=True)
            nb = mm / np.linalg.norm(mm, axis=1, keepdims=True)
            sens.append((f"K={k2}", (na @ nb.T).max(axis=1)))
    nmf = NMF(n_components=K, random_state=SEED, init="nndsvda", max_iter=400).fit(TfidfTransformer().fit_transform(Xt))
    sens.append(("NMF", match(best.components_, nmf.components_)))
    # 댓글 하나 단위 (블로그 제외 짧은 글은 빼고 토큰 5개 이상)
    single = d[~d["near_dup"] & (d["tokens"].str.split().str.len() >= 5)]
    rng = np.random.default_rng(SEED)
    single = single.loc[rng.choice(single.index, min(30000, len(single)), replace=False)]
    Xs = CountVectorizer(analyzer=str.split, binary=True, vocabulary=vocab).fit_transform(single["tokens"])
    sens.append(("글 하나 단위", match(best.components_, fit_lda(Xs, K).components_)))
    words = topic_words(best.components_, vocab, 15)
    sens_df = pd.DataFrame({"topic": [f"T{i + 1:02d}" for i in range(K)],
                            "top_words": [" ".join(w[:10]) for w in words],
                            **{name: v.round(3) for name, v in sens}})

    # D3 토픽 비중 (모든 문서)
    theta = best.transform(X)
    tcols = [f"T{i + 1:02d}" for i in range(K)]
    th = pd.concat([u[["company", "platform", "unit", "n_docs", "d_n", *ISSUES]], pd.DataFrame(theta, columns=tcols)],
                   axis=1)
    th["phase"] = pd.cut(th["d_n"], [p[0] - 0.5 for p in PHASES] + [180.5], labels=[p[2] for p in PHASES])

    def wmean(g: pd.DataFrame) -> pd.Series:
        return pd.Series(np.average(g[tcols], axis=0, weights=g["n_docs"]), index=tcols)
    prev_phase = th.groupby(["company", "phase"], observed=True).apply(wmean, include_groups=False).reset_index()
    prev_pf = th.groupby(["company", "platform"]).apply(wmean, include_groups=False).reset_index()
    prev_co = th.groupby("company").apply(wmean, include_groups=False).reindex(CO_ORDER).reset_index()

    # D4 쟁점 사전과 비교 (문서 단위 Spearman)
    corr = pd.DataFrame([{"topic": t, "issue": i, "spearman": spearmanr(th[t], th[i])[0]} for t in tcols for i in ISSUES])
    best_issue = corr.loc[corr.groupby("topic")["spearman"].idxmax()].set_index("topic")

    # D5 시기별 핵심 키워드
    kw = period_keywords(d, load_bundles())

    topics = sens_df[["topic", "top_words"]].copy()
    topics["share_all"] = np.average(theta, axis=0, weights=u["n_docs"]).round(3)
    topics["best_issue"] = best_issue.loc[tcols, "issue"].to_numpy()
    topics["best_issue_rho"] = best_issue.loc[tcols, "spearman"].round(3).to_numpy()
    for co in CO_ORDER:
        topics[f"share_{co}"] = prev_co.set_index("company").loc[co, tcols].round(3).to_numpy()

    save(kt, "d1_k_selection")
    save(topics, "d1_topics")
    save(sens_df, "d2_sensitivity")
    save(prev_phase, "d3_prevalence_phase")
    save(prev_pf, "d3_prevalence_platform")
    save(corr, "d4_topic_issue_corr")
    save(kw, "d5_period_keywords")
    labels = {t: f"{t} {' '.join(w[:3])}" for t, w in zip(tcols, words)}
    fig_prevalence(prev_phase, labels)

    print("\n## D1\n" + md(kt))
    print("\n## 토픽\n" + md(topics))
    print("\n## D2\n" + md(sens_df.drop(columns="top_words")))
    print("\n## D3 시기\n" + md(prev_phase))
    print("\n## D3 플랫폼\n" + md(prev_pf))
    print("\n## D5\n" + md(kw, 2))


if __name__ == "__main__":
    main()
