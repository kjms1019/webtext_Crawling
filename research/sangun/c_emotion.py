"""계보 C 2단계: KOTE 점수를 공통 감정 범주로 묶고, 정답으로 검증한 뒤 H3 감정 부분과 RQ2를 다시 본다.

묶는 표 (정답을 보기 전에 고정. 11_labeling_guide.md 5절의 정의에 맞춤)
- 분노: 화남/분노, 증오/혐오, 짜증, 역겨움/징그러움 (화, 욕설, 비난, 처벌 요구)
- 불안과 공포: 불안/걱정, 공포/무서움 (내 정보와 돈 걱정, 2차 피해)
- 불신과 냉소: 의심/불신, 어이없음, 한심함, 지긋지긋 (비꼼, 체념, 기업 말을 못 믿음)
- 기타: 위 셋이 기준값을 넘지 않을 때 (실망, 슬픔, 감정이 드러나지 않는 부정)
불평/불만은 거의 모든 부정 글에 높게 나와 어느 범주에도 넣지 않는다.
ICM(Jin, Pang, Cameron 2012) 보조 분석을 위해 불안(불안/걱정)과 공포(공포/무서움)를 따로도 센다.

판정 규칙: 범주 점수 = 묶음 안 감정 점수의 최댓값 + 범주 보정값 w. 가장 높은 범주가 기준값 tau 이상이면 그 범주,
아니면 기타. 동점이면 분노 > 불안과 공포 > 불신과 냉소 (11 문서 순서).
- 규칙 0: tau = 0.5, w = 0 (미리 정한 값)
- 규칙 1: 정답 dev에서 tau, w를 격자 탐색해 macro-F1이 가장 높은 값. test로 평가한다. 본 분석은 규칙 1.

분석
C1 검증: 정답 test(부정 문항)에서 기존 LLM 감정, 규칙 0, 규칙 1의 정확도와 macro-F1.
C2 감정 분포: 기업 x 플랫폼. 블로그는 긴 글이라 따로 보고 합계에서 뺀 값도 낸다 (14 문서 C).
C3 RQ2: 기업별 불안과 공포 비율 (블로그 제외), 묶음(unit_id) 부트스트랩 95% 신뢰구간.
C4 시기별 감정 (ICM: 초기에는 불안이 주된 감정인가).
C5 H3 감정 부분: 발표 묶음 전후 7일 분노 비율 차이를 유형별로, 주변 발표 없는 날과 비교 (지역 위약).

입력: DATA/analysis/sangun/c_kote_scores.csv (c_kote.py), DATA/labels/gold.csv, DATA/processed/docs_labeled.csv,
      DATA/analysis/hypotheses/bundles.csv
출력: DATA/analysis/sangun/c_*.csv, research/sangun/figures/c_*.png

    python research/sangun/c_emotion.py
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common_sangun import (CO_KO, CO_ORDER, DATA, DAYS, ENC, FIG, MIN_N, OUT, PF_KO, PF_ORDER, SEED, load_bundles,
                           load_docs, local_placebo, md, plt, save, setup_fonts, window_sums)

EMO = ["분노", "불안과 공포", "불신과 냉소", "기타"]
GROUPS = {"분노": ["화남/분노", "증오/혐오", "짜증", "역겨움/징그러움"],
          "불안과 공포": ["불안/걱정", "공포/무서움"],
          "불신과 냉소": ["의심/불신", "어이없음", "한심함", "지긋지긋"]}
PHASES = [(0, 7, "D0 ~ D+7"), (8, 30, "D+8 ~ D+30"), (31, 90, "D+31 ~ D+90"), (91, 180, "D+91 ~ D+180")]


def group_scores(k: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({g: k[c].max(axis=1) for g, c in GROUPS.items()}, index=k.index)


def classify(gs: pd.DataFrame, tau: float, w: tuple[float, float, float]) -> pd.Series:
    s = gs + np.array(w)
    top = s.to_numpy().argmax(axis=1)  # 동점이면 앞 범주(분노 > 불안 > 불신)
    lab = np.array(list(GROUPS))[top]
    return pd.Series(np.where(s.max(axis=1) >= tau, lab, "기타"), index=gs.index)


def scores(y: pd.Series, p: pd.Series) -> dict:
    return {"n": len(y), "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, labels=EMO, average="macro",
                                                                              zero_division=0)}


def validate(k: pd.DataFrame, gold: pd.DataFrame, docs: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    g = gold[gold["감정"] != ""].merge(k, on=["company", "doc_id"], how="left")
    g = g.merge(docs[["company", "doc_id", "emotion"]], on=["company", "doc_id"], how="left")
    g["llm"] = g["emotion"].fillna("").replace("", "기타")
    gs = group_scores(g)
    dev, test = g["split"] == "dev", g["split"] == "test"
    grid = []
    for tau in np.arange(0.2, 0.95, 0.05):
        for w in itertools.product([-0.2, -0.1, 0, 0.1, 0.2], repeat=3):
            p = classify(gs[dev], tau, w)
            grid.append((f1_score(g.loc[dev, "감정"], p, labels=EMO, average="macro", zero_division=0), tau, w))
    f1, tau, w = max(grid, key=lambda x: (round(x[0], 6), -abs(np.sum(x[2]))))
    rule1 = {"tau": round(float(tau), 2), "w": w}
    g["rule0"], g["rule1"] = classify(gs, 0.5, (0, 0, 0)), classify(gs, tau, w)
    rows = []
    for name in ["llm", "rule0", "rule1"]:
        for sp, m in [("dev", dev), ("test", test), ("전체", dev | test)]:
            rows.append({"classifier": name, "split": sp, **scores(g.loc[m, "감정"], g.loc[m, name])})
    cm = pd.DataFrame(confusion_matrix(g.loc[test, "감정"], g.loc[test, "rule1"], labels=EMO), index=EMO, columns=EMO)
    cm_llm = pd.DataFrame(confusion_matrix(g.loc[test, "감정"], g.loc[test, "llm"], labels=EMO), index=EMO, columns=EMO)
    cms = pd.concat([cm.assign(classifier="rule1"), cm_llm.assign(classifier="llm")]).rename_axis("gold").reset_index()
    return pd.DataFrame(rows), rule1, cms


def dist(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    t = pd.crosstab([df[b] for b in by], df[col], normalize="index").reindex(columns=EMO, fill_value=0)
    t["n"] = df.groupby(by).size()
    return t.reset_index()


def boot_share(df: pd.DataFrame, col: str, val: str, reps: int = 2000) -> tuple[float, float]:
    """unit_id 묶음 부트스트랩으로 비율의 95% 신뢰구간 (같은 기사, 영상의 댓글은 서로 독립이 아니다)."""
    rng = np.random.default_rng(SEED)
    g = df.groupby("unit_id")[col].agg(hit=lambda s: (s == val).sum(), n="size")
    h, n = g["hit"].to_numpy(), g["n"].to_numpy()
    idx = rng.integers(0, len(g), (reps, len(g)))
    r = h[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def anger_daily(neg: pd.DataFrame) -> pd.DataFrame:
    """기업 x 일(합계)의 부정 글 수와 감정별 수 (새 감정)."""
    x = neg.assign(d_n=neg["d_n"].astype(int), n_neg=1, n_anger=(neg["emo_c"] == "분노").astype(int),
                   n_fear=(neg["emo_c"] == "불안과 공포").astype(int),
                   n_anger_llm=(neg["emotion"] == "분노").astype(int))
    g = x.groupby(["company", "d_n"])[["n_neg", "n_anger", "n_fear", "n_anger_llm"]].sum()
    full = pd.MultiIndex.from_product([CO_ORDER, list(DAYS)], names=["company", "d_n"])
    return g.reindex(full, fill_value=0).reset_index()


def anger_deltas(day: pd.DataFrame) -> pd.DataFrame:
    cols = ["n_neg", "n_anger", "n_anger_llm", "n_fear"]
    pre, post = window_sums(day, cols, 7)
    ok = (pre["n_neg"] >= MIN_N) & (post["n_neg"] >= MIN_N)
    out = pd.DataFrame({"d7_anger": post["n_anger"] / post["n_neg"] - pre["n_anger"] / pre["n_neg"],
                        "d7_anger_llm": post["n_anger_llm"] / post["n_neg"] - pre["n_anger_llm"] / pre["n_neg"],
                        "d7_fear": post["n_fear"] / post["n_neg"] - pre["n_fear"] / pre["n_neg"]})
    return out.where(ok).reset_index()


def fig_phase(ph: pd.DataFrame) -> None:
    colors = {"분노": "#d1495b", "불안과 공포": "#00798c", "불신과 냉소": "#edae49", "기타": "#9e9e9e"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, co in zip(axes, CO_ORDER):
        p = ph[ph["company"] == co].set_index("phase")
        bottom = np.zeros(len(p))
        for e in EMO:
            ax.bar(range(len(p)), p[e], bottom=bottom, color=colors[e], label=e)
            bottom += p[e].to_numpy()
        ax.set_xticks(range(len(p)), p.index, fontsize=8)
        ax.set_title(f"{CO_KO[co]}: 부정 글의 감정 (KOTE 재라벨, 블로그 제외)")
    axes[0].set_ylabel("부정 글 중 비율")
    axes[-1].legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "c_emotion_phase.png", dpi=150)
    plt.close(fig)


def main() -> None:
    setup_fonts()
    FIG.mkdir(exist_ok=True)
    k = pd.read_csv(OUT / "c_kote_scores.csv", encoding=ENC, dtype={"doc_id": str})
    gold = pd.read_csv(DATA / "labels" / "gold.csv", dtype=str, keep_default_na=False, encoding=ENC)
    docs = load_docs()
    full = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False, encoding=ENC,
                       usecols=["company", "doc_id", "emotion"])
    docs = docs.merge(full, on=["company", "doc_id"], how="left")

    val, rule1, cms = validate(k, gold, docs)
    print("규칙 1:", rule1)
    neg = docs[(docs["in_analysis"] == "1") & (docs["sentiment"] == "부정")].merge(k, on=["company", "doc_id"])
    gs = group_scores(neg)
    neg["emo_c"] = classify(gs, rule1["tau"], rule1["w"])
    neg["anx_only"] = neg["불안/걱정"] >= neg["공포/무서움"]  # 불안과 공포 안에서 불안이 더 강한가
    nb = neg[neg["platform"] != "BLOG"]

    # C2 분포
    d_co = dist(nb, ["company"], "emo_c").assign(classifier="KOTE 규칙1")
    d_llm = dist(nb, ["company"], "emotion").assign(classifier="LLM(공통)")
    d_pf = dist(neg, ["company", "platform"], "emo_c")
    # C3 RQ2
    rq2 = []
    for co in CO_ORDER:
        x = nb[nb["company"] == co]
        lo, hi = boot_share(x, "emo_c", "불안과 공포")
        f = x[x["emo_c"] == "불안과 공포"]
        rq2.append({"company": co, "n_neg": len(x), "fear_share": (x["emo_c"] == "불안과 공포").mean(),
                    "ci_lo": lo, "ci_hi": hi, "anxiety_within_fear": f["anx_only"].mean() if len(f) else np.nan,
                    "fear_share_llm": (x["emotion"] == "불안과 공포").mean()})
    rq2 = pd.DataFrame(rq2)
    chi_p = chi2_contingency(pd.crosstab(nb["company"], nb["emo_c"]))[1]
    # C4 시기
    nb = nb.assign(phase=pd.cut(nb["d_n"], [p[0] - 0.5 for p in PHASES] + [180.5], labels=[p[2] for p in PHASES]))
    ph = dist(nb.dropna(subset=["phase"]), ["company", "phase"], "emo_c")
    # C5 H3
    daily = anger_daily(neg)
    cand = pd.concat([anger_deltas(g.sort_values("d_n")).assign(company=co) for co, g in daily.groupby("company")],
                     ignore_index=True)
    b = load_bundles().drop(columns=["d7_anger"]).merge(cand, on=["company", "d_n"], how="left")  # 공통 d7_anger는 LLM 감정
    groups = {"전체": pd.Series(True, index=b.index), "방어 중심": b["type_center"] == "방어 중심",
              "재건 중심": b["type_center"] == "재건 중심", "사과 없음": b["type_combo"] == "사과 없음"}
    h3 = pd.DataFrame([{"group": g, "metric": m, **local_placebo(b, cand, m, mask)}
                       for m in ["d7_anger", "d7_anger_llm", "d7_fear"] for g, mask in groups.items()])

    save(val, "c1_validation")
    save(cms, "c1_confusion_test")
    save(pd.concat([d_co, d_llm]), "c2_emotion_company")
    save(d_pf, "c2_emotion_platform")
    save(rq2.assign(chi2_p_company=chi_p), "c3_rq2_fear")
    save(ph, "c4_emotion_phase")
    save(h3, "c5_h3_anger_placebo")
    save(b[["bundle_id", "events", "type_center", "type_combo", "d7_anger", "d7_anger_llm", "d7_fear"]], "c5_bundles")
    save(neg[["company", "doc_id", "platform", "d_n", "emotion", "emo_c", "anx_only"]].rename(
        columns={"emotion": "emotion_llm", "emo_c": "emotion_C"}), "c_emotion_labels")
    fig_phase(ph)

    print("\n## C1\n" + md(val))
    print("\n## 혼동 (test)\n" + md(cms, 0))
    print("\n## C2 기업\n" + md(pd.concat([d_co, d_llm])))
    print("\n## C2 플랫폼\n" + md(d_pf))
    print(f"\n## C3 (기업 x 감정 카이제곱 p = {chi_p:.2e})\n" + md(rq2))
    print("\n## C4\n" + md(ph))
    print("\n## C5\n" + md(h3))


if __name__ == "__main__":
    main()
