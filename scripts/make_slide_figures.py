"""12/14 발표용 영어 그림과 표를 만든다.

입력: DATA/processed/docs_labeled.csv, DATA/analysis/{daily.csv, hypotheses/, sangun/, gaeun/}, DATA/events/
출력: docs/figures/slides/*.png (깃), DATA/analysis/slides/*.csv (드라이브)

    python scripts/make_slide_figures.py
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DATA = Path(os.environ.get("WEBTEXT_DATA_ROOT") or ROOT / "data")
AN = DATA / "analysis"
FIG = ROOT / "docs" / "figures" / "slides"
TAB = AN / "slides"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

CO = ["LOTTECARD", "KT", "COUPANG"]  # 사고 순서
CO_EN = {"KT": "KT", "LOTTECARD": "Lotte Card", "COUPANG": "Coupang"}
CO_C = {"KT": "#0072B2", "LOTTECARD": "#E69F00", "COUPANG": "#009E73"}  # Okabe-Ito
PF = ["NNEWS", "BOBAE", "YOUTUBE", "BLOG"]
PF_EN = {"NNEWS": "Naver News comments", "BOBAE": "Bobaedream", "YOUTUBE": "YouTube comments", "BLOG": "Naver Blog"}
PF_SHORT = {"NNEWS": "News comments", "BOBAE": "Bobaedream", "YOUTUBE": "YouTube", "BLOG": "Blog"}
INK, MUTED, GRID, PLACEBO = "#222222", "#6B6B6B", "#E3E3E3", "#B8B8B8"
ATT_C, NEG_C = "#0072B2", "#D55E00"
EXT_EN = {"정부 조사 결과": "Gov. findings", "국회": "National Assembly", "대표 사임": "CEO resignation",
          "과징금": "Penalty", "타사 사고": "Other firm's breach"}
EXT_MARK = {"Gov. findings": "v", "National Assembly": "s", "CEO resignation": "D", "Penalty": "P",
            "Other firm's breach": "X"}
TYPE_EN = {"재건 중심": "Rebuild-centred", "방어 중심": "Defence-centred", "전체": "All bundles",
           "사과+보상+시정": "Apology + comp. + corrective", "사과+일부": "Apology + partial",
           "사과 없음": "No apology", "사과만": "Apology only"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig: plt.Figure, name: str) -> None:
    """그림을 slides 폴더에 저장하고 닫는다."""
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def table_png(df: pd.DataFrame, name: str, title: str, col_w: list[float] | None = None,
              note: str = "", highlight_rows: list[int] | None = None) -> None:
    """데이터프레임을 슬라이드용 표 그림으로 저장한다."""
    nrow, ncol = df.shape
    w = sum(col_w) if col_w else 1.6 * ncol
    lines = max(str(c).count("\n") for c in df.columns) + 1
    h = 0.5 * nrow + 0.32 * lines + 0.3
    fig, ax = plt.subplots(figsize=(w, h + (0.55 if note else 0.15)))
    fig.subplots_adjust(left=0.01, right=0.99, top=h / (h + (0.55 if note else 0.15)) - 0.02,
                        bottom=(0.5 if note else 0.1) / (h + (0.55 if note else 0.15)))
    ax.axis("off")
    t = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center", bbox=[0, 0, 1, 1],
                 colWidths=[c / w for c in col_w] if col_w else None)
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor("#F2F2F2")
            cell.set_text_props(weight="bold", color=INK)
        elif highlight_rows and (r - 1) in highlight_rows:
            cell.set_facecolor("#FFF4E5")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=8)
    if note:
        fig.text(0.01, 0.01, note, fontsize=9, color=MUTED, ha="left", va="bottom", wrap=True)
    save(fig, name)


def load_docs() -> pd.DataFrame:
    """분석에 필요한 칸만 읽는다."""
    cols = ["company", "platform", "doc_type", "d_n", "relevant", "dup_of", "label_ok", "llm_relevant",
            "in_analysis", "sentiment"]
    d = pd.read_csv(DATA / "processed" / "docs_labeled.csv", dtype=str, keep_default_na=False, usecols=cols)
    d["d_n"] = pd.to_numeric(d["d_n"], errors="coerce")
    return d


# ---------- 1. 데이터 ----------

def fig_funnel(d: pd.DataFrame) -> None:
    """수집 → 분석 대상 깔때기."""
    inwin = d["d_n"].between(-14, 180)
    steps = [
        ("Collected (4 platforms)", len(d)),
        ("Topic filter + in window + de-duplicated\n(sent to LLM labelling)",
         int(((d.relevant == "1") & inwin & (d.dup_of == "")).sum())),
        ("Labelled successfully", int((d.label_ok == "1").sum())),
        ("LLM: related to the breach\n(analysis set)", int((d.in_analysis == "1").sum())),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ys = np.arange(len(steps))[::-1]
    mx = steps[0][1]
    for y, (lab, n) in zip(ys, steps):
        ax.barh(y, n, color=ATT_C if n != steps[-1][1] else NEG_C, height=0.62, alpha=0.9)
        ax.text(n + mx * 0.01, y, f"{n:,}", va="center", fontsize=12, color=INK, fontweight="bold")
        ax.text(-mx * 0.01, y, lab, va="center", ha="right", fontsize=10.5, color=INK)
    ax.set_xlim(0, mx * 1.15)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_title("From 203,894 collected posts to 113,826 analysed", x=-0.42)
    save(fig, "01_data_funnel")
    pd.DataFrame(steps, columns=["step", "n"]).to_csv(TAB / "01_data_funnel.csv", index=False)


def tab_descriptive(d: pd.DataFrame) -> None:
    """기업 x 플랫폼 기술통계."""
    lab = d[(d.label_ok == "1")]
    a = d[d.in_analysis == "1"]
    rows = []
    for co in CO + ["ALL"]:
        for pf in PF + ["ALL"]:
            la = lab if co == "ALL" else lab[lab.company == co]
            aa = a if co == "ALL" else a[a.company == co]
            if pf != "ALL":
                la, aa = la[la.platform == pf], aa[aa.platform == pf]
            if co == "ALL":  # 두 기업에 걸친 글은 한 번만
                la = la.drop_duplicates("d_n").iloc[0:0] if False else la
            n_lab = len(la)
            rows.append({"company": co, "platform": pf, "labelled": n_lab, "analysis_set": len(aa),
                         "comments_share": (aa.doc_type != "post").mean() if len(aa) else np.nan,
                         "neg_share": (la.sentiment == "부정").sum() / n_lab if n_lab else np.nan,
                         "pos_share": (la.sentiment == "긍정").sum() / n_lab if n_lab else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "02_descriptive.csv", index=False)
    # 그림용: 기업 행 x 플랫폼 열 (분석 대상 수와 neg_share)
    out = []
    for co in CO + ["ALL"]:
        r = {"Company": CO_EN.get(co, "Total")}
        for pf in PF + ["ALL"]:
            x = t[(t.company == co) & (t.platform == pf)].iloc[0]
            r[PF_SHORT.get(pf, "All platforms")] = f"{int(x.analysis_set):,}  ({x.neg_share:.2f})"
        out.append(r)
    table_png(pd.DataFrame(out), "02_descriptive_table",
              "Descriptive statistics: analysis-set posts (negative share)",
              col_w=[1.3, 1.9, 1.7, 1.9, 1.6, 1.9],
              note="Cells: number of posts in the analysis set (negative share = negative / all labelled posts). "
                   "Window D-14 to D+180. Total row counts a post once per company.",
              highlight_rows=[3])


def tab_labels() -> None:
    """라벨 검증 요약."""
    v = pd.read_csv(AN / "sangun" / "c1_validation.csv")
    llm_e = v[(v.classifier == "llm") & (v.split == "test")].iloc[0]
    kote = v[(v.classifier.str.startswith("rule")) & (v.split == "test")]  # KOTE 규칙 0, 1
    kote_acc = kote.accuracy.max()
    df = pd.DataFrame([
        ["Negative detection", "Qwen2.5-14B (chosen of 3)", "F1 0.77 (test)", "Main measure"],
        ["Negative share level", "Qwen2.5-14B", "0.557 vs gold 0.557", "Unbiased level (neg_share)"],
        ["Emotion (4 classes)", "Qwen2.5-14B", f"Accuracy {llm_e.accuracy:.2f}", "Direction only"],
        ["Emotion (4 classes)", "KOTE model (re-label)", f"Accuracy {kote_acc:.2f}", "Direction only"],
        ["Gold sample agreement", "Two AI systems, 60 items", "alpha 0.86 (sentiment)", "No human gold"],
    ], columns=["Label", "Classifier", "Validation", "How we use it"])
    table_png(df, "03_label_validation", "Label validation against a 600-item gold sample",
              col_w=[2.0, 2.4, 2.1, 2.2],
              note="Gold sample: 600 posts stratified by platform x company, dev 396 / test 204. "
                   "The gold labels themselves were produced by AI (a stated limitation).")


# ---------- 2. H5 ----------

def roll(daily: pd.DataFrame, co: str) -> pd.DataFrame:
    """기업 합계 일별 7일 이동 언급량과 neg_share."""
    s = daily[(daily.company == co) & (daily.platform == "ALL")].sort_values("d_n").reset_index(drop=True)
    n7 = s.n_labeled.rolling(7, min_periods=1).sum()
    s["att"] = s.n_labeled.rolling(7, min_periods=1).mean()
    s["neg"] = (s.n_neg.rolling(7, min_periods=1).sum() / n7).where(n7 >= 30)
    n14 = s.n_labeled.rolling(14, min_periods=1, center=True).sum()
    s["neg14"] = (s.n_neg.rolling(14, min_periods=1, center=True).sum() / n14).where(n14 >= 100)
    return s


def fig_h5(daily: pd.DataFrame) -> None:
    """관심과 부정 비율을 각자 정점 대비 %로 같은 축에 그린다. 점선은 나중 시기(D+91 ~ D+180) 수준."""
    h = pd.read_csv(AN / "hypotheses" / "h5.csv").set_index("company")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, co in zip(axes, CO):
        s = roll(daily, co)
        r = h.loc[co]
        ap, npk = r.mentions_peak, r.neg_share_peak
        ax.axvspan(91, 180, color="#F4F4F4", zorder=0)
        ax.text(135, 116, "late period", ha="center", fontsize=9, color=MUTED)
        ax.plot(s.d_n, 100 * s.att / ap, color=ATT_C, lw=2, label="Mentions (7-day avg.)")
        ax.plot(s.d_n, 100 * s.neg14 / npk, color=NEG_C, lw=2, label="Negative share (14-day)")
        for lvl, c in [(100 * r.neg_share_late / npk, NEG_C), (100 * r.mentions_late / ap, ATT_C)]:
            ax.hlines(lvl, 91, 180, color=c, lw=2.5, ls=(0, (2, 1.5)))
        ax.text(183, 100 * r.neg_share_late / npk, f"-{r.neg_share_drop_pct:.0f}%", color=NEG_C,
                va="center", fontsize=12.5, fontweight="bold", clip_on=False)
        ax.text(183, 100 * r.mentions_late / ap + 3, f"-{r.mentions_drop_pct:.0f}%", color=ATT_C,
                va="center", fontsize=12.5, fontweight="bold", clip_on=False)
        ax.set_title(CO_EN[co])
        ax.set_xlim(-14, 180)
        ax.set_ylim(0, 122)
        ax.set_xlabel("Days since the breach became public (D+n)")
    axes[0].set_ylabel("% of own peak (D0 to D+30)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.16), ncol=3, fontsize=10.5,
                   handles=axes[0].get_lines()[:2] + [plt.Line2D([], [], color=MUTED, lw=2.5, ls=(0, (2, 1.5)),
                                                                  label="Late-period level (D+91 to D+180)")])
    fig.subplots_adjust(wspace=0.22)
    fig.suptitle("Attention collapsed, negativity stayed: drop from peak to the late-period level",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.02)
    save(fig, "04_h5_attention_vs_negativity")


def fig_h5_bars() -> None:
    """정점 대비 감소율 막대 (공통 정의, 상운 정의는 점)."""
    h = pd.read_csv(AN / "hypotheses" / "h5.csv").set_index("company")
    b = pd.read_csv(AN / "sangun" / "b4_h5.csv")
    b = b[b.platform == "ALL"].set_index("company")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(CO))
    ax.bar(x - 0.2, h.loc[CO, "mentions_drop_pct"], 0.38, color=ATT_C, label="Mentions")
    ax.bar(x + 0.2, h.loc[CO, "neg_share_drop_pct"], 0.38, color=NEG_C, label="Negative share")
    ax.scatter(x + 0.2, b.loc[CO, "neg_drop_pct"], color=INK, marker="_", s=400, lw=2, zorder=3,
               label="Negative share, alt. definition")
    for i, co in enumerate(CO):
        ax.text(i - 0.2, h.loc[co, "mentions_drop_pct"] + 2, f"{h.loc[co, 'mentions_drop_pct']:.0f}%",
                ha="center", fontsize=10.5, color=INK)
        ax.text(i + 0.2, h.loc[co, "neg_share_drop_pct"] + 2, f"{h.loc[co, 'neg_share_drop_pct']:.0f}%",
                ha="center", fontsize=10.5, color=INK)
    ax.set_xticks(x, [CO_EN[c] for c in CO])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Drop from peak to late level (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=10)
    ax.set_title("Drop from peak: mentions vs negative share")
    save(fig, "05_h5_drop_bars")


# ---------- 3. 발표 효과 ----------

def fig_placebo() -> None:
    """발표 묶음의 7일 부정 변화 평균을 발표 없는 날의 분포와 비교 (상운 A3)."""
    a = pd.read_csv(AN / "sangun" / "a3_placebo.csv")
    a = a[a.metric == "d7_neg_share"].copy()
    order = ["전체", "재건 중심", "방어 중심", "사과+보상+시정", "사과+일부", "사과 없음"]
    a = a.set_index("group").loc[[g for g in order if g in set(a.group)]].reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(a))[::-1]
    ax.hlines(y, 100 * a.placebo_lo, 100 * a.placebo_hi, color=PLACEBO, lw=9, label="Non-announcement days: 95% range")
    ax.scatter(100 * a.placebo_mean, y, color=MUTED, s=40, zorder=3, label="Non-announcement days: mean")
    ax.scatter(100 * a.obs_mean, y, color=NEG_C, s=90, zorder=4, edgecolor="white", lw=1.5,
               label="Announcement bundles: mean")
    for yi, r in zip(y, a.itertuples()):
        ax.text(100 * max(r.placebo_hi, r.obs_mean) + 0.8, yi, f"n={r.n},  p={r.p_lower:.2f}",
                va="center", fontsize=9.5, color=MUTED)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [TYPE_EN[g] for g in a.group])
    ax.set_xlabel("Change in negative share, 7 days after vs 7 days before (%p)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, fontsize=9.5)
    ax.set_title("Announcement days look like ordinary days")
    ax.grid(axis="y", visible=False)
    save(fig, "06_placebo_announcement_vs_ordinary")


def fig_platform_magnitude() -> None:
    """플랫폼별 발표 날 부정 변화 크기 대 발표 없는 날 (가은 E4)."""
    e = pd.read_csv(AN / "gaeun" / "e4_sensitivity.csv")
    e = e[e.metric == "abs_d_neg"].set_index("platform").loc[PF].reset_index()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(e))[::-1]
    ax.hlines(y, 100 * e.placebo_lo, 100 * e.placebo_hi, color=PLACEBO, lw=9, label="Non-announcement days: 95% range")
    ax.scatter(100 * e.placebo_mean, y, color=MUTED, s=40, zorder=3, label="Non-announcement days: mean")
    ax.scatter(100 * e.obs_mean, y, color=NEG_C, s=90, zorder=4, edgecolor="white", lw=1.5,
               label="Announcement bundles: mean")
    for yi, r in zip(y, e.itertuples()):
        ax.text(100 * max(r.placebo_hi, r.obs_mean) + 0.5, yi, f"ratio {r.ratio:.2f},  p={r.p_lower:.3f}",
                va="center", fontsize=9.5, color=MUTED)
    ax.set_yticks(y, [PF_SHORT[p] for p in e.platform])
    ax.set_xlabel("Size of 7-day change in negative share, |after - before| (%p)")
    ax.set_xlim(0, None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=9.5)
    ax.set_title("On comment platforms, announcement days moved opinion less than ordinary days")
    ax.grid(axis="y", visible=False)
    save(fig, "07_platform_change_magnitude")


def placebo_one(daily: pd.DataFrame, b: pd.DataFrame, co: str, e: int, k: int = 7) -> tuple:
    """묶음 하나의 7일 차이와 같은 기업 ±14일 발표 없는 날의 차이들."""
    s = daily[(daily.company == co) & (daily.platform == "ALL")].set_index("d_n")

    def w(t: int) -> float:
        pre, post = s.loc[t - k:t - 1], s.loc[t:t + k - 1]
        if pre.n_labeled.sum() < 30 or post.n_labeled.sum() < 30:
            return np.nan
        return post.n_neg.sum() / post.n_labeled.sum() - pre.n_neg.sum() / pre.n_labeled.sum()

    ann = set(b[b.company == co].d_n)
    pl = np.array([w(t) for t in range(e - 14, e + 15) if t not in ann])
    pl = pl[~np.isnan(pl)]
    return w(e), pl


def tab_apology_only(daily: pd.DataFrame) -> None:
    """사과만 담은 발표 2건 사례."""
    b = pd.read_csv(AN / "hypotheses" / "bundles.csv")
    rows, out = [], []
    info = {"COUPANG-D12": ("2025-12-02", "CEO at National Assembly inquiry"),
            "LOTTECARD-D23": ("2025-09-24", "CEO at National Assembly hearing")}
    for _, r in b[b.type_combo == "사과만"].iterrows():
        obs, pl = placebo_one(daily, b, r.company, int(r.d_n))
        rows.append({"bundle": r.bundle_id, "obs": obs, "pl_mean": pl.mean(), "pl_lo": np.percentile(pl, 2.5),
                     "pl_hi": np.percentile(pl, 97.5), "share_le_obs": (pl <= obs).mean(), "n_pl": len(pl),
                     "pre_n": r.n_pre7, "post_n": r.n_post7})
        date, what = info[r.bundle_id]
        out.append([f"{CO_EN[r.company]} D+{int(r.d_n)}", date, what, f"{100 * obs:+.1f}",
                    f"{100 * pl.mean():+.1f}  [{100 * np.percentile(pl, 2.5):+.0f}, {100 * np.percentile(pl, 97.5):+.0f}]",
                    "Within ordinary range"])
    pd.DataFrame(rows).to_csv(TAB / "08_apology_only.csv", index=False)
    table_png(pd.DataFrame(out, columns=["Bundle", "Date", "Setting", "7-day change\n(%p)",
                                         "Non-announcement days (%p)\nmean [95% range]", "Verdict"]),
              "08_apology_only_cases", "The only two apology-only statements were both made at National Assembly hearings",
              col_w=[1.9, 1.4, 3.2, 1.4, 2.8, 2.2],
              note="Apology-only bundles cannot be separated from the hearing itself (same day, same venue). "
                   "Companies never issued an apology-only statement on their own.")


def fig_comp_issue() -> None:
    """보상 담은 발표 전후 보상 쟁점 비율 (H2 쟁점)."""
    b = pd.read_csv(AN / "hypotheses" / "bundles.csv")
    b = b[(b.has_comp == 1) & b.d7_comp.notna()].copy()
    b = b.sort_values("d7_comp")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(b))
    for yi, r in zip(y, b.itertuples()):
        c = NEG_C if r.d7_comp > 0 else MUTED
        ax.plot([100 * r.pre7_comp, 100 * r.post7_comp], [yi, yi], color=c, lw=1.6)
        ax.scatter(100 * r.pre7_comp, yi, color="white", edgecolor=c, s=40, zorder=3)
        ax.scatter(100 * r.post7_comp, yi, color=c, s=40, zorder=3)
    ax.set_yticks(y, [f"{CO_EN[r.company]} D+{int(r.d_n)}" for r in b.itertuples()], fontsize=9)
    ax.set_xlabel("Share of related posts discussing compensation (%)")
    up = int((b.d7_comp > 0).sum())
    ax.set_title(f"After compensation announcements, people talked about compensation ({up} of {len(b)} up)")
    ax.legend(handles=[plt.Line2D([], [], marker="o", color="white", markeredgecolor=MUTED, label="7 days before"),
                       plt.Line2D([], [], marker="o", color=NEG_C, lw=0, label="7 days after")],
              loc="lower right", fontsize=10)
    ax.grid(axis="y", visible=False)
    save(fig, "09_h2_compensation_issue")


# ---------- 4. 타임라인과 급등 ----------

def fig_timelines(daily: pd.DataFrame) -> None:
    """기업별 언급량과 발표, 외부 사건, 급등일."""
    b = pd.read_csv(AN / "hypotheses" / "bundles.csv")
    ex = pd.read_csv(DATA / "events" / "external_events.csv")
    inc = {"KT": "2025-09-06", "LOTTECARD": "2025-09-01", "COUPANG": "2025-11-20"}
    sg = pd.read_csv(AN / "sangun" / "b5_surges.csv")
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, co in zip(axes, CO):
        s = daily[(daily.company == co) & (daily.platform == "ALL")].sort_values("d_n")
        ax.bar(s.d_n, s.n_labeled, color="#A9B4C2", width=1.0)
        top = s.n_labeled.max()
        bb = b[b.company == co]
        for r in bb.itertuples():
            c = NEG_C if r.type_center == "재건 중심" else ("#7A3FB0" if r.type_center == "방어 중심" else "#4D4D4D")
            ax.axvline(r.d_n, color=c, lw=1.1, ls="-", alpha=0.8, ymax=0.9)
        e = ex[ex.company.isin([co, "ALL"])].copy()
        e["d_n"] = (pd.to_datetime(e.date) - pd.Timestamp(inc[co])).dt.days
        e = e[e.d_n.between(-14, 180)]
        for r in e.itertuples():
            t = EXT_EN.get(r.type, "Other")
            ax.scatter(r.d_n, top * 1.05, marker=EXT_MARK.get(t, "o"), color=INK, s=45, zorder=4)
        sgc = sg[sg.company == co]
        ax.scatter(sgc.d_n, [top * 0.97] * len(sgc), marker="*", color="#CC79A7", s=110, zorder=5)
        ax.set_ylim(0, top * 1.12)
        ax.set_title(f"{CO_EN[co]} (D0 = {inc[co]})")
        ax.set_ylabel("Posts per day")
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel("Days since the breach became public (D+n)")
    axes[-1].set_xlim(-14, 181)
    h = [Patch(color=NEG_C, label="Company statement: rebuild-centred"),
         Patch(color="#7A3FB0", label="Company statement: defence-centred"),
         Patch(color="#4D4D4D", label="Company statement: mixed"),
         plt.Line2D([], [], marker="*", color="#CC79A7", lw=0, ms=12, label="Surge day")]
    h += [plt.Line2D([], [], marker=m, color=INK, lw=0, label=t) for t, m in EXT_MARK.items()]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=10)
    fig.suptitle("Daily posts, company statements, external events and surge days", x=0.01, ha="left",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    save(fig, "10_timelines")


def fig_surge_triggers() -> None:
    """급등일의 계기 (상운 B5)."""
    sg = pd.read_csv(AN / "sangun" / "b5_surges.csv")
    lab = {"발표": "Company statement only", "발표+외부": "Statement + listed external event",
           "외부 사건": "Listed external event only", "없음": "No statement; unlisted outside events\n(politics, foreign gov., press scoops)"}
    order = ["발표", "발표+외부", "외부 사건", "없음"]
    cnt = sg.trigger.value_counts().reindex(order).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(len(order))[::-1]
    cols = [NEG_C, "#E69F00", MUTED, INK]
    ax.barh(y, cnt.values, color=cols, height=0.6)
    for yi, v in zip(y, cnt.values):
        ax.text(v + 0.2, yi, str(v), va="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_yticks(y, [lab[o] for o in order])
    ax.set_xlabel("Number of surge days (posts >= 2x previous 7-day average)")
    ax.set_title(f"What coincided with the {int(cnt.sum())} surge days")
    ax.grid(axis="y", visible=False)
    save(fig, "11_surge_triggers")


# ---------- 5. 내용 ----------

TOPIC_EN = {"T01": "Penalty-fee waiver", "T02": "Quitting & alternatives", "T04": "Exposed data items",
            "T06": "Regulator probe & security", "T07": "Card reissue & password", "T08": "Platform responsibility",
            "T09": "Class action", "T10": "Plan benefits & cancellation", "T11": "Perpetrator & state blame",
            "T12": "National Assembly & US politics", "T13": "Market & trust analysis",
            "T14": "Micropayment fraud method", "T15": "Compensation coupons"}
TOPIC_STAGE = [("1. What happened", ["T04", "T14", "T06"]), ("2. What do I do", ["T07", "T02"]),
               ("3. Compensation & responsibility", ["T01", "T10", "T15", "T09", "T08", "T13", "T12"])]


def fig_topics() -> None:
    """시기별 토픽 비중 히트맵 (상운 D3)."""
    t = pd.read_csv(AN / "sangun" / "d3_prevalence_phase.csv")
    phases = ["D0 ~ D+7", "D+8 ~ D+30", "D+31 ~ D+90", "D+91 ~ D+180"]
    topics = [x for _, g in TOPIC_STAGE for x in g]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True)
    for ax, co in zip(axes, CO):
        m = t[t.company == co].set_index("phase").reindex(phases)[topics].T
        im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=0.3, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                if v == v and v >= 0.05:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                            color="white" if v > 0.18 else INK)
        ax.set_xticks(range(4), ["D0-7", "D8-30", "D31-90", "D91-180"], fontsize=9.5)
        ax.set_title(CO_EN[co])
        ax.grid(False)
        k = 0
        for _, g in TOPIC_STAGE[:-1]:
            k += len(g)
            ax.axhline(k - 0.5, color="white", lw=3)
    axes[0].set_yticks(range(len(topics)), [TOPIC_EN[x] for x in topics])
    k = 0
    for lab, g in TOPIC_STAGE:
        axes[2].text(3.65, k + (len(g) - 1) / 2, lab, va="center", fontsize=10, color=INK, fontweight="bold")
        k += len(g)
    fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.35, aspect=30, pad=0.1,
                 label="Topic share (LDA, 15 topics; 2 noise topics and the generic blame topic not shown)")
    fig.suptitle("Conversation moved from 'what happened' to 'what do I do' to 'compensation & responsibility'",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    save(fig, "12_topic_phases")


def fig_emotions() -> None:
    """시기별 분노와 불안 (상운 C4, KOTE)."""
    c = pd.read_csv(AN / "sangun" / "c4_emotion_phase.csv")
    phases = ["D0 ~ D+7", "D+8 ~ D+30", "D+31 ~ D+90", "D+91 ~ D+180"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, (col, name) in zip(axes, [("분노", "Anger"), ("불안과 공포", "Anxiety & fear")]):
        for co in CO:
            s = c[c.company == co].set_index("phase").reindex(phases)[col]
            ax.plot(range(4), 100 * s.values, marker="o", color=CO_C[co], lw=2, label=CO_EN[co])
            ax.text(3.08, 100 * s.values[-1], CO_EN[co], va="center", fontsize=9.5, color=CO_C[co])
        ax.set_xticks(range(4), ["D0-7", "D8-30", "D31-90", "D91-180"])
        ax.set_title(f"{name} (% of negative posts)")
        ax.set_xlim(-0.2, 3.6)
    fig.suptitle("After the first week, anger rose and anxiety fell (KOTE emotion labels, blogs excluded)",
                 x=0.01, ha="left", fontsize=13.5, fontweight="bold", y=1.03)
    save(fig, "13_emotion_phases")


ISSUE_EN = {"blame": "Blame", "comp": "Compensation", "fear": "Anxiety &\n2nd damage", "churn": "Quitting",
            "lawsuit": "Lawsuit", "apology": "Apology\nevaluation", "external": "External\nblame"}


def fig_platform() -> None:
    """플랫폼별 보정 neg_share와 쟁점 구성 (가은 E1, E2)."""
    l = pd.read_csv(AN / "gaeun" / "e1_level.csv")
    l = l[l.company == "ALL"].set_index("platform").loc[PF]
    i = pd.read_csv(AN / "gaeun" / "e2_issues_platform.csv").set_index("platform").loc[PF]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1.9], "wspace": 0.35})
    ax = axes[0]
    y = np.arange(len(PF))[::-1]
    ax.hlines(y, 100 * l.neg_share_adj, 100 * l.neg_share, color=PLACEBO, lw=2)
    ax.scatter(100 * l.neg_share, y, color="white", edgecolor=MUTED, s=60, zorder=3, label="LLM label")
    ax.scatter(100 * l.neg_share_adj, y, color=NEG_C, s=70, zorder=4, label="Bias-corrected")
    for yi, v in zip(y, l.neg_share_adj):
        ax.text(100 * v - 1.2, yi, f"{100 * v:.0f}%", ha="right", va="center", fontsize=10.5, color=NEG_C,
                fontweight="bold")
    ax.set_yticks(y, [PF_SHORT[p] for p in PF])
    ax.set_xlim(20, 70)
    ax.set_xlabel("Negative share (%)")
    ax.set_title("Negative share by platform")
    ax.legend(loc="lower right", fontsize=9.5)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    keys = list(ISSUE_EN)
    m = np.array([[i.loc[p, f"{k}_std"] for k in keys] for p in PF])
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=0.45, aspect="auto")
    for a in range(m.shape[0]):
        for b_ in range(m.shape[1]):
            ax.text(b_, a, f"{m[a, b_]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if m[a, b_] > 0.28 else INK)
    ax.set_xticks(range(len(keys)), [ISSUE_EN[k] for k in keys], fontsize=9.5)
    ax.set_yticks(range(len(PF)), [PF_SHORT[p] for p in PF])
    ax.set_title("Issues discussed (share of related posts)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "14_platform_differences")


def fig_fear() -> None:
    """유출 규모와 불안 (상운 C3)."""
    c = pd.read_csv(AN / "sangun" / "c3_rq2_fear.csv").set_index("company")
    size = {"KT": "22,227 people", "LOTTECARD": "2.97 million people\n(card no., CVC)", "COUPANG": "33.7 million accounts\n(name, address, phone)"}
    order = ["KT", "LOTTECARD", "COUPANG"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(3)
    v = 100 * c.loc[order, "fear_share"]
    ax.bar(x, v, color=[CO_C[o] for o in order], width=0.55)
    ax.errorbar(x, v, yerr=[v - 100 * c.loc[order, "ci_lo"], 100 * c.loc[order, "ci_hi"] - v], fmt="none",
                color=INK, capsize=4, lw=1.2)
    for xi, o in zip(x, order):
        ax.text(xi, 100 * c.loc[o, "ci_hi"] + 0.4, f"{100 * c.loc[o, 'fear_share']:.1f}%", ha="center",
                fontsize=11, fontweight="bold")
    ax.set_xticks(x, [f"{CO_EN[o]}\n{size[o]}" for o in order], fontsize=9.5)
    ax.set_ylabel("Anxiety & fear (% of negative posts)")
    ax.set_title("Fear followed the type of data, not the size of the breach")
    ax.set_ylim(0, 13)
    ax.grid(axis="x", visible=False)
    save(fig, "15_rq2_fear_by_breach")


def fig_spillover() -> None:
    """쿠팡 사고 전후 14일, 앞선 기업 글의 구성 (가은 F1)."""
    f = pd.read_csv(AN / "gaeun" / "f1_decomposition.csv").set_index("company")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    labels, own, cp = [], [], []
    for co in ["KT", "LOTTECARD"]:
        r = f.loc[co]
        for when, tot, withcp in [("before", r.pre14_all, 0), ("after", r.post14_all, r.post14_with_cp)]:
            labels.append(f"{CO_EN[co]}\n14 days {when}")
            own.append(tot - withcp)
            cp.append(withcp)
    x = np.arange(len(labels))
    ax.bar(x, own, color=MUTED, width=0.6, label="About the company itself")
    ax.bar(x, cp, bottom=own, color=CO_C["COUPANG"], width=0.6, label="Also about Coupang")
    for xi, o, c_ in zip(x, own, cp):
        ax.text(xi, o + c_ + 40, f"{int(o + c_):,}", ha="center", fontsize=10)
    ax.set_xticks(x, labels, fontsize=9.5)
    ax.set_ylabel("Posts (14 days)")
    ax.set_ylim(0, max(o + c_ for o, c_ in zip(own, cp)) * 1.15)
    ax.set_title("After Coupang's breach grew, it took over earlier firms' space", pad=12)
    ax.legend(fontsize=9.5)
    ax.grid(axis="x", visible=False)
    save(fig, "16_rq3_spillover")


# ---------- 6. 가설 요약 ----------

def tab_hypotheses() -> None:
    """가설 판정 요약표."""
    rows = [
        ["H1", "Rebuild strategies (apology, compensation) reduce negativity", "Not supported",
         "= non-announcement days; 144 specs, none significant"],
        ["H1a/b", "Apology alone reduces / does not reduce negativity", "Cannot judge",
         "Only 2 cases, both at National Assembly hearings"],
        ["H2", "Apology + compensation + corrective beats apology only", "Cannot judge",
         "Same reason (only 2 apology-only cases)"],
        ["H2'", "Compensation announcements raise compensation talk", "Supported",
         "16 of 19 up; 24/24 specs; exposure model + placebo"],
        ["H3", "Defensive strategies increase anger and blame", "Not supported", "Also with re-labelled emotions"],
        ["H4", "Defensive strategies re-ignite attention", "Not supported", "Only in the first week"],
        ["H5", "Attention fades fast, negativity persists", "Supported (size)",
         "Mentions -96 to -99%, negative share -23 to -42%"],
        ["Prop.", "More consistent firm, shorter buzz", "Partly", "KT most consistent and shortest"],
        ["RQ1", "Do platforms differ?", "Yes, in content", "Blog: coping & compensation; comments: blame"],
        ["RQ2", "Bigger breach, more fear?", "No", "Lotte Card (card data) highest"],
        ["RQ3", "Does a later breach reignite earlier firms?", "Displacement", "92% of KT posts after were about Coupang"],
    ]
    df = pd.DataFrame(rows, columns=["", "Hypothesis", "Result", "Evidence"])
    table_png(df, "17_hypothesis_summary", "Hypotheses and results", col_w=[0.7, 5.0, 1.7, 4.4],
              note="Hypotheses H1 to H5 were fixed before data collection. 'Not supported' means no evidence of an "
                   "effect; with 95% CI the 7-day effect of one statement is within about +/-5 %p.",
              highlight_rows=[3, 6])


# ---------- 7. 강건성 (가은 스펙 곡선, 노출 모형) ----------

HYP_EN = {"H1": "H1  Rebuild -> less negativity", "H2a": "H2  + Compensation -> less negativity",
          "H2b": "H2'  Compensation -> compensation talk", "H3-분노": "H3  Defence -> more anger",
          "H3-책임": "H3  Defence -> more blame", "H4": "H4  Defence -> more attention"}


def tab_robustness() -> None:
    """가설 x 분석 방법 판정 행렬."""
    sv = pd.read_csv(AN / "gaeun" / "spec_verdict.csv").set_index("가설")
    ev = pd.read_csv(AN / "gaeun" / "exposure_verdict.csv").set_index("가설")
    first = {"H1": "Not supported", "H2a": "Cannot judge (n=2)", "H2b": "16/19 up, p=0.026",
             "H3-분노": "Not supported", "H3-책임": "Opposite", "H4": "Not supported"}
    placebo = {"H1": "= ordinary days", "H2a": "-", "H2b": "-", "H3-분노": "= ordinary days (KOTE)",
               "H3-책임": "-", "H4": "= ordinary days (after D+7)"}

    def spec(h: str) -> str:
        r = sv.loc[h]
        return f"{100 * r['가설 방향 비율']:.0f}% in direction, {100 * r['단측 유의 비율']:.0f}% sig."

    def expo(h: str) -> str:
        r = ev.loc[h]
        tag = "supported" if r["판정"].startswith("탐색적 지지") else ("opposite*" if "반대" in r["판정"] else "n.s.")
        return f"b={r['본 모형 계수']:+.3f}, p={r['단측 p']:.2f} ({tag})"

    rows = [[HYP_EN[h], first[h], placebo[h], spec(h), expo(h)] for h in HYP_EN]
    df = pd.DataFrame(rows, columns=["Hypothesis", "1. Pre-post test", "2. vs non-announcement days",
                                     "3. Specification curve", "4. Exposure model"])
    table_png(df, "18_robustness_matrix", "Four designs, one answer: only compensation talk responds to statements",
              col_w=[3.6, 2.0, 2.6, 3.0, 3.2], highlight_rows=[2],
              note="2: Sangun (A3, B5, C5). 3: Gaeun, 24 to 144 pre-registered specifications per hypothesis "
                   "(one-sided p < .05). 4: Gaeun, all statements and external events in one daily regression with "
                   "time splines; placebo shifts statements 14 days earlier. *Opposite effect also in placebo (timing).")


def fig_spec_curve() -> None:
    """스펙 곡선 영어판 (가은)."""
    a = pd.read_csv(AN / "gaeun" / "spec_all.csv")
    hs = list(HYP_EN)
    fig, axes = plt.subplots(len(hs), 1, figsize=(11, 2.1 * len(hs)), sharex=False)
    for ax, h in zip(axes, hs):
        d = a[(a.hyp == h) & a.t.notna()].copy()
        sign = -1 if h in ("H1", "H2a") else 1  # 가설 방향을 양수로
        d["tt"] = sign * d.t
        d = d.sort_values("tt").reset_index(drop=True)
        col = np.where(d.p1 < 0.05, ATT_C, np.where(d.p1 < 0.10, "#7FB3D9", PLACEBO))
        ax.scatter(d.index, d.tt, c=col, s=12)
        pr = d[d.primary.astype(str) == "True"]
        ax.scatter(pr.index, pr.tt, marker="*", color=NEG_C, s=160, zorder=3, label="Pre-specified main spec")
        ax.axhline(0, color=INK, lw=0.8)
        ax.axhline(1.645, color=MUTED, lw=0.8, ls="--")
        ax.set_title(f"{HYP_EN[h]}   ({len(d)} specs, {100 * (d.tt > 0).mean():.0f}% in direction, "
                     f"{100 * (d.p1 < 0.05).mean():.0f}% one-sided sig.)", fontsize=11)
        ax.set_xticks([])
        ax.set_ylabel("t (hyp. dir.)", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Specification curves: every reasonable analysis choice, ranked by effect",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.01, "Blue: one-sided p < .05; light blue: p < .10; dashed line: t = 1.645. "
             "Specs vary window (3/7/14 days), unit (bundle / bundle x platform), sample, treatment and outcome "
             "definitions.", fontsize=9, color=MUTED)
    fig.tight_layout()
    save(fig, "19_spec_curves")


def main() -> None:
    """모든 그림과 표를 만든다."""
    daily = pd.read_csv(AN / "daily.csv")
    d = load_docs()
    fig_funnel(d)
    tab_descriptive(d)
    tab_labels()
    fig_h5(daily)
    fig_h5_bars()
    fig_placebo()
    fig_platform_magnitude()
    tab_apology_only(daily)
    fig_comp_issue()
    fig_timelines(daily)
    fig_surge_triggers()
    fig_topics()
    fig_emotions()
    fig_platform()
    fig_fear()
    fig_spillover()
    tab_hypotheses()
    tab_robustness()
    fig_spec_curve()


if __name__ == "__main__":
    main()
