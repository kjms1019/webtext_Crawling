"""교수님 피드백 보완 부분(docs/21_feedback_report_section.md)에 쓸 한국어 그림을 만든다.

입력 (드라이브 DATA/analysis/):
    junmo/method_compare.csv, junmo/full_agreement.csv, junmo/gtest_summary_{qwen,bert,kote}.csv
    stat_tests/{base,bert,kote}/tests.csv, h5.csv, bundles.csv, placebo_days7.csv
출력: docs/figures/feedback/*.png (깃)

    python research/junmo/make_feedback_figures.py

가설 번호는 발표 슬라이드 기준이다 (상운 stat_tests의 H5 = 슬라이드 H1, H1 = H2, H2-쟁점 = H5).
위약 분포 그림(f03)은 상운 stat_tests.placebo_test와 같은 방법(±14일, 1만 번, 같은 시드)으로 다시 뽑는다.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DATA = Path(os.environ.get("WEBTEXT_DATA_ROOT") or ROOT / "data")
AN = DATA / "analysis"
ST = AN / "stat_tests"
JM = AN / "junmo"
FIG = ROOT / "docs" / "figures" / "feedback"
FIG.mkdir(parents=True, exist_ok=True)

# 색: 세 라벨은 범주형 1~3번(파랑, 주황, 청록), 비교 기준(발표 없는 날, 다른 방법)은 회색
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
GRAY, GRAY_D = "#b8b8b8", "#8a8a8a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LAB = {"base": "Qwen (본 분석)", "bert": "KcELECTRA", "kote": "KOTE"}
LAB_C = {"base": BLUE, "bert": ORANGE, "kote": AQUA}
CO = ["KT", "LOTTECARD", "COUPANG"]
CO_KO = {"KT": "KT", "LOTTECARD": "롯데카드", "COUPANG": "쿠팡"}
PF_KO = {"NNEWS": "네이버 뉴스 댓글", "BOBAE": "보배드림", "YOUTUBE": "유튜브 댓글", "BLOG": "네이버 블로그"}
RADIUS, REPS, SEED = 14, 10_000, 20261218  # 상운 stat_tests 기본값과 같게


def korean_font() -> str:
    for name in ["Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "Malgun Gothic", "Noto Sans CJK KR"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    raise SystemExit("한글 글꼴을 찾지 못했다")


plt.rcParams.update({
    "font.family": korean_font(), "font.size": 11, "axes.unicode_minus": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def note(fig: plt.Figure, text: str, y: float = -0.02) -> None:
    fig.text(0.01, y, text, ha="left", va="top", fontsize=9, color=MUTED, linespacing=1.5)


def p_txt(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.2 else f"{p:.2f}"


def tests(tag: str) -> pd.DataFrame:
    return pd.read_csv(ST / tag / "tests.csv")


def row(t: pd.DataFrame, test_prefix: str) -> pd.Series:
    return t[t["test"].str.startswith(test_prefix)].iloc[0]


# ---------------------------------------------------------------- f01 방법 비교 (발표 12-1장)

def f01_method_compare() -> None:
    m = pd.read_csv(JM / "method_compare.csv")
    m = m[~m["method"].str.contains("기준 0.5")].reset_index(drop=True)
    names = {
        "Qwen2.5-14B (본 연구)": ("Qwen2.5-14B", "본 연구 · 프롬프트 라벨링"),
        "KcELECTRA 미세조정": ("KcELECTRA", "BERT 계열 · 미세조정"),
        "KLUE-BERT 미세조정": ("KLUE-BERT", "BERT · 미세조정"),
        "TF-IDF + 로지스틱": ("TF-IDF + 로지스틱", "기존 기계학습"),
        "KOTE (dev 기준값)": ("KOTE", "사람 라벨로 학습된 공개 모델"),
        "감성사전 (KNU)": ("KNU 감성사전", "기존 사전 방식"),
    }
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(m))[::-1]
    for yi, (_, r) in zip(y, m.iterrows()):
        is_q = r["method"].startswith("Qwen")
        ax.barh(yi, r["macro_f1"], height=0.58, color=BLUE if is_q else GRAY, zorder=2)
        ax.plot([r["lo"], r["hi"]], [yi, yi], color=INK, lw=1.3, zorder=3)
        for x in (r["lo"], r["hi"]):
            ax.plot([x, x], [yi - 0.12, yi + 0.12], color=INK, lw=1.3, zorder=3)
        ax.text(r["hi"] + 0.012, yi, f"{r['macro_f1']:.3f}", va="center", fontsize=11,
                fontweight="bold" if is_q else "normal")
        if is_q:
            ptxt = "비교 기준"
        else:
            p = r["mcnemar_p_vs_qwen"]
            ptxt = ("p < 0.001" if p < 0.001 else f"p = {p_txt(p)}") + ("  Qwen보다 유의하게 낮음" if p < 0.05 else "  차이 유의하지 않음")
        ax.text(1.0, yi, ptxt, va="center", fontsize=10, color=INK if is_q or r["mcnemar_p_vs_qwen"] < 0.05 else MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{names[s][0]}\n{names[s][1]}" for s in m["method"]], fontsize=10.5)
    for lbl, s in zip(ax.get_yticklabels(), m["method"]):
        if s.startswith("Qwen"):
            lbl.set_fontweight("bold")
    ax.set_xlim(0, 1.0)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("macro-F1 (부정 여부 판별, 높을수록 정확)")
    ax.text(1.0, len(m) - 0.35, "Qwen과 차이 (McNemar)", fontsize=10, color=MUTED, fontweight="bold")
    ax.set_title("Qwen 라벨이 가장 정확했고, 사전·TF-IDF·KOTE보다는 유의하게 높았다", pad=22)
    ax.text(0, 1.02, "정답 test 204개(학습에 안 쓴 문제)로 부정 여부를 맞힌 정도. 막대 끝 선은 95% 부트스트랩 신뢰구간",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    note(fig, "학습과 설정 고르기는 dev 396개에서만 했다. KcELECTRA·KLUE-BERT는 dev 5겹 교차검증으로 에폭을 골랐고, 시드 5개 평균은 0.719, 0.691이다.\n"
              "KOTE는 우리 정답을 보지 않은 모델이다. dev에서 고른 기준값 0.84를 썼다(기준 0.5에서는 글의 86%를 부정으로 보고 0.500).\n"
              "정답 600개는 AI 라벨이므로 사람 판단과의 일치도가 아니라 AI 정답과의 일치도다.")
    save(fig, "f01_method_compare")


# ---------------------------------------------------------------- f02 G-test의 한계 (발표 14장, Q5)

def f02_gtest_vs_ordinary() -> None:
    rows = []
    for tag, f in [("base", "qwen"), ("bert", "bert"), ("kote", "kote")]:
        s = pd.read_csv(JM / f"gtest_summary_{f}.csv")
        r = s[(s["metric"] == "부정 비율") & (s["group"] == "재건 중심")].iloc[0]
        rows.append({"tag": tag, "bund_g": r["g_sig"] / r["k"], "ord_g": r["ordinary_g_sig_rate"],
                     "bund_a": r["adj_sig"] / r["k"], "ord_a": r["ordinary_adj_sig_rate"],
                     "down": int(r["g_sig_down"]), "up": int(r["g_sig_up"]), "k": int(r["k"])})
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    x = np.arange(len(d))
    w = 0.36
    for ax, (b, o, ttl) in zip(axes, [("bund_g", "ord_g", "G-test 그대로 (글을 독립으로 봄)"),
                                       ("bund_a", "ord_a", "날짜 쏠림(과산포) 보정 뒤")]):
        ax.bar(x - w / 2 - 0.01, d[b] * 100, w, color=BLUE, label="재건 중심 발표 24묶음", zorder=2)
        ax.bar(x + w / 2 + 0.01, d[o] * 100, w, color=GRAY, label="발표 없는 날", zorder=2)
        for xi, (bv, ov) in enumerate(zip(d[b], d[o])):
            ax.text(xi - w / 2 - 0.01, bv * 100 + 1.5, f"{bv * 100:.0f}%", ha="center", fontsize=10.5)
            ax.text(xi + w / 2 + 0.01, ov * 100 + 1.5, f"{ov * 100:.0f}%", ha="center", fontsize=10.5, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels([LAB[t] for t in d["tag"]])
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl, fontsize=12, pad=8)
    axes[0].set_ylabel("p < 0.05로 '유의'가 나온 비율 (%)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2, fontsize=10)
    fig.suptitle("G-test는 발표가 없는 날도 대부분 '유의'로 판정한다", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.04)
    fig.text(0.01, 0.97, "발표(또는 아무 날) 전 7일 대 후 7일 부정 비율의 2x2 G-test. 발표 묶음과 평소 날의 유의 비율이 거의 같다",
             fontsize=10, color=MUTED)
    q = d.iloc[0]
    note(fig, f"Qwen 라벨에서 유의한 {q['down'] + q['up']}묶음 중 {q['down']}개는 감소, {q['up']}개는 증가로 방향도 갈렸다. "
              "한 기사·영상에 달린 댓글은 서로 닮아 독립이 아니기 때문이다.\n"
              "기사·영상 단위 군집을 반영한 로지스틱 회귀와 BH 보정을 쓰면 32묶음 중 3개만 유의하다(상운). "
              "그래서 판정은 묶음 단위 위약 순열 검정으로 했다.", y=-0.08)
    save(fig, "f02_gtest_vs_ordinary_days")


# ---------------------------------------------------------------- f03 위약 순열 검정 (발표 14·16장)

def placebo_draws(bw: pd.DataFrame, cand: pd.DataFrame, mask: pd.Series, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """상운 stat_tests.placebo_test와 같은 방법으로 위약 평균 분포를 뽑는다."""
    rng = np.random.default_rng(SEED)
    b = bw[mask & bw[metric].notna()]
    obs, pools = [], []
    for _, r in b.iterrows():
        c = cand[(cand["company"] == r["company"]) & ((cand["d_n"] - r["d_n"]).abs() <= RADIUS) & cand[metric].notna()]
        if len(c):
            obs.append(r[metric])
            pools.append(c[metric].to_numpy())
    draws = np.column_stack([rng.choice(p, REPS) for p in pools]).mean(axis=1)
    return np.array(obs), draws


def f03_placebo() -> None:
    bw = pd.read_csv(ST / "base" / "bundles.csv")
    cand = pd.read_csv(ST / "base" / "placebo_days7.csv")
    t = tests("base")
    specs = [
        ("H2  재건 중심 발표 → 부정 감소", bw["type_center"] == "재건 중심", "d7_neg_share", "-", "재건 중심 발표 뒤 부정 감소", 100, "부정 비율 변화 (%p)"),
        ("H3  방어 중심 발표 → 분노 증가", bw["type_center"] == "방어 중심", "d7_anger", "+", "방어 중심 발표 뒤 분노 비율", 100, "분노 비율 변화 (%p)"),
        ("H4  방어 중심 발표 → 글 수 증가", (bw["type_center"] == "방어 중심") & (bw["d_n"] >= 7), "d7_log_mentions", "+",
         "방어 중심 발표 뒤 언급량 증가", 1, "글 수 변화 (로그 비)"),
        ("H5  보상 발표 → 보상 쟁점 증가", bw["has_comp"] == 1, "d7_comp", "+", "보상 발표 뒤 보상 쟁점", 100, "보상 쟁점 비율 변화 (%p)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (ttl, mask, metric, exp, tname, scale, xl) in zip(axes.flat, specs):
        obs, draws = placebo_draws(bw, cand, mask, metric)
        r = row(t, tname)
        om = obs.mean()
        p_check = (1 + ((draws <= om) if exp == "-" else (draws >= om)).sum()) / (1 + REPS)
        assert abs(p_check - r["p_main"]) < 1e-9, (tname, p_check, r["p_main"])
        ax.hist(draws * scale, bins=40, color=GRAY, edgecolor="white", linewidth=0.5, zorder=2)
        lo, hi = np.percentile(draws * scale, [2.5, 97.5])
        ax.axvline(om * scale, color=BLUE, lw=2.2, zorder=3)
        ymax = ax.get_ylim()[1]
        unit = "%p" if scale == 100 else ""
        sign = lambda v: f"{v:+.1f}{unit}" if scale == 100 else f"{v:+.2f}"
        right = om * scale >= hi
        ax.annotate(f"실제 발표\n{sign(om * scale)}", (om * scale, ymax * 0.97), xytext=(-6 if right else 6, 0),
                    textcoords="offset points", color=BLUE, fontsize=10, va="top", ha="right" if right else "left",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=5)
        ax.text(0.02, 0.97, f"묶음 {len(obs)}개\n발표 없었을 때 평균 {sign(draws.mean() * scale)}\n"
                            f"p = {p_txt(r['p_main'])}   Holm p = {p_txt(r['p_holm'])}",
                transform=ax.transAxes, fontsize=9.5, va="top", color=INK, linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9), zorder=5)
        ax.set_title(ttl, fontsize=12, pad=6)
        ax.set_xlabel(xl, fontsize=10)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        lo_all = min(draws.min(), om) * scale
        hi_all = max(draws.max(), om) * scale
        pad = (hi_all - lo_all) * 0.15
        ax.set_xlim(lo_all - pad * (2.2 if om * scale >= hi else 1), hi_all + pad)
    fig.suptitle("위약 순열 검정: 발표가 없었어도 나올 변화와 비교했다", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.03)
    fig.text(0.01, 0.985, "회색: 같은 기업 발표일 ±14일 안의 발표 없는 날을 가짜 발표일로 뽑아 평균 낸 값 1만 번. "
                          "파란 선이 회색 분포 끝에 있을수록 발표 효과가 있다", fontsize=10, color=MUTED)
    fig.tight_layout(h_pad=2.2)
    note(fig, "Qwen 라벨, 발표 전 7일 대 후 7일. p는 기대 방향 한쪽 검정, Holm p는 주 가설 여섯 개를 함께 보정한 값이다. "
              "H4는 사고 초기 급증을 빼려고 D+7 이후 발표만 썼다.\n"
              "H1(글 수 대 부정 비율)은 발표 효과가 아니라 두 지표의 감소 폭 비교라서 따로 검정했다(f05).")
    save(fig, "f03_placebo_permutation")


# ---------------------------------------------------------------- 표 그림 도우미

def draw_table(ax: plt.Axes, header: list[str], body: list[list[str]], widths: list[float],
               fills: list[list[str | None]] | None = None, bold_cols: tuple[int, ...] = (0,),
               row_h: float = 1.0, head_h: float = 0.8, fs: float = 10.5) -> None:
    ax.axis("off")
    total_w = sum(widths)
    n = len(body)
    total_h = head_h + row_h * n
    ax.set_xlim(0, total_w)
    ax.set_ylim(total_h, 0)
    x0 = np.concatenate([[0], np.cumsum(widths)])
    for j, h in enumerate(header):
        ax.add_patch(Rectangle((x0[j], 0), widths[j], head_h, color="#f2f2f2", lw=0))
        ax.text(x0[j] + 0.15, head_h / 2, h, va="center", ha="left", fontsize=fs, fontweight="bold", color=INK)
    for i, r in enumerate(body):
        y = head_h + row_h * i
        for j, c in enumerate(r):
            f = fills[i][j] if fills else None
            if f:
                ax.add_patch(Rectangle((x0[j] + 0.04, y + 0.06), widths[j] - 0.08, row_h - 0.12, color=f, lw=0))
            ax.text(x0[j] + 0.15, y + row_h / 2, c, va="center", ha="left", fontsize=fs, color=INK,
                    fontweight="bold" if j in bold_cols else "normal", linespacing=1.35)
        ax.plot([0, total_w], [y, y], color=GRID, lw=0.8)
    ax.plot([0, total_w], [total_h, total_h], color=MUTED, lw=0.8)
    ax.plot([0, total_w], [head_h, head_h], color=MUTED, lw=0.8)


SUPPORT, WEAK, NONE_ = "#cce3fd", "#e8f1fc", None


def verdict_short(v: str) -> tuple[str, str | None]:
    if v == "지지":
        return "지지", SUPPORT
    if v.startswith("보정 전"):
        return "보정 전 유의\n(약한 지지)", WEAK
    if v.startswith("효과 없음과 동등"):
        return "효과 없음과 동등\n(±5%p 안)", NONE_
    if v.startswith("판단 불가"):
        return "효과 확인 안 됨", NONE_
    return v, NONE_


# ---------------------------------------------------------------- f04 판정 요약표 (발표 16장 대체)

def f04_verdict_table() -> None:
    t = tests("base")
    h1 = pd.read_csv(ST / "base" / "h5.csv")
    r1, r2, r3, r4, r5 = (row(t, "언급량이 부정"), row(t, "재건 중심 발표 뒤 부정 감소 (7일"), row(t, "방어 중심 발표 뒤 분노"),
                          row(t, "방어 중심 발표 뒤 언급량"), row(t, "보상 발표 뒤 보상 쟁점"))
    d3 = row(t, "H1 변형: 3일")["p_tost_excess"]
    d14 = row(t, "H1 변형: 14일")["p_tost_excess"]
    body = [
        ["H1", "글 수 감소율 ≠\n부정 비율 감소율",
         f"세 기업 모두 D < 0 (각 p {p_txt(h1['p_D'].max())})\nHolm p = {p_txt(r1['p_holm'])}", "지지"],
        ["H2", "사과·보상(재건) →\n부정 감소",
         f"{r2['obs_mean'] * 100:+.1f}%p, 평소 {r2['placebo_mean'] * 100:+.1f}%p, p = {p_txt(r2['p_main'])}\n"
         f"TOST p = {r2['p_tost_excess']:.3f} (3일·14일 창 {d3:.3f}, {d14:.3f})", "효과 확인 안 됨\n(있어도 ±5%p 안)"],
        ["H3", "변명·부인(방어) →\n분노 증가",
         f"{r3['obs_mean'] * 100:+.1f}%p, p = {p_txt(r3['p_main'])}\n묶음 {int(r3['n'])}개, 찾을 수 있는 최소 효과 {r3['mde_excess'] * 100:.1f}%p",
         "판단 불가"],
        ["H4", "변명·부인(방어) →\n글 수 증가", f"로그 비 {r4['obs_mean']:+.2f}, p = {p_txt(r4['p_main'])}\n묶음 {int(r4['n'])}개", "판단 불가"],
        ["H5", "보상 → 보상 쟁점 증가",
         f"{r5['obs_mean'] * 100:+.1f}%p, 평소 대비 {r5['excess_mean'] * 100:+.1f}%p\np = {p_txt(r5['p_main'])}, Holm p = {p_txt(r5['p_holm'])}",
         "보정 전 유의\n(약한 지지)"],
    ]
    fills = [[None, None, None, SUPPORT], [None] * 4, [None] * 4, [None] * 4, [None, None, None, WEAK]]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(left=0.01, right=0.99)
    draw_table(ax, ["가설", "내용", "주 검정 결과 (Qwen 라벨)", "판정"], body, [0.9, 2.6, 4.9, 2.0], fills, bold_cols=(0, 3))
    ax.set_title("가설 판정 요약: 보정 뒤에도 지지되는 것은 H1", pad=12)
    note(fig, "H2~H5는 묶음 단위 위약 순열 검정, H1은 7일 블록 부트스트랩(세 기업 모두 성립해야 지지). 표본이 충분한 주 가설 여섯 개(책임 추궁 포함)를 Holm으로 보정했다.\n"
              "판정 규칙은 결과를 보기 전에 정했다: Holm p < 0.05 지지, 보정 전 p < 0.05 약한 지지, 동등성(TOST) p < 0.05면 효과 없음과 동등.",
         y=0.02)
    save(fig, "f04_verdict_table")


# ---------------------------------------------------------------- f05 H1 (발표 17장)

def f05_h1_drop() -> None:
    h = pd.read_csv(ST / "base" / "h5.csv").set_index("company").loc[CO]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(CO))[::-1] * 1.0
    hgt = 0.34
    for yi, co in zip(y, CO):
        r = h.loc[co]
        ax.barh(yi + hgt / 2 + 0.01, r["mentions_drop_pct"], hgt, color=GRAY_D, zorder=2)
        ax.barh(yi - hgt / 2 - 0.01, r["neg_drop_pct"], hgt, color=ORANGE, zorder=2)
        ax.plot([r["neg_drop_ci_lo"], r["neg_drop_ci_hi"]], [yi - hgt / 2 - 0.01] * 2, color=INK, lw=1.2, zorder=3)
        ax.text(r["mentions_drop_pct"] + 1, yi + hgt / 2 + 0.01,
                f"{r['mentions_drop_pct']:.1f}%  (하루 {r['early_mentions']:,.0f} → {r['late_mentions']:,.0f}건)", va="center", fontsize=10)
        ax.text(max(r["neg_drop_ci_hi"], r["neg_drop_pct"]) + 1.5, yi - hgt / 2 - 0.01,
                f"{r['neg_drop_pct']:.1f}%  ({r['early_neg_share'] * 100:.1f}% → {r['late_neg_share'] * 100:.1f}%)"
                + ("  유의하지 않음" if r["p_neg_declined"] >= 0.05 else ""), va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{CO_KO[c]}\n초기 {h.loc[c, 'early_window'].replace(' ', '')}" for c in CO])
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-10, 135)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("초기 7일 대비 나중(D+91~D+180) 감소율 (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=GRAY_D, label="글 수 (관심)"), Patch(color=ORANGE, label="부정 비율 (평가)")],
              loc="lower right", fontsize=10)
    ax.set_title("H1: 글은 96~99% 줄었지만 부정 비율은 6~34%만 줄었다", pad=22)
    ax.text(0, 1.02, "두 지표 모두 같은 초기 구간(글 수가 가장 많던 7일)과 비교. 검은 선은 부정 비율 감소율의 95% 신뢰구간",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    note(fig, "D = log(글 수 잔존율) - log(부정 비율 잔존율)는 세 기업 모두 0보다 작았다(7일 블록 부트스트랩, 모두 p < 0.001). Qwen 라벨.\n"
              "발표 때의 23~37%는 부정 비율 최대 7일을 정점으로 골라 평균 회귀로 부풀려진 값이다. 같은 초기 구간을 쓰면 6~34%다.")
    save(fig, "f05_h1_volume_vs_negativity")


# ---------------------------------------------------------------- f06 라벨 강건성 판정 (새 슬라이드)

def f06_robustness_matrix() -> None:
    T = {k: tests(k) for k in LAB}
    hyps = [("H1", "글 수 ≠ 부정", "언급량이 부정", "holm"), ("H2", "재건 → 부정 감소", "재건 중심 발표 뒤 부정 감소 (7일", "main"),
            ("H3", "방어 → 분노 증가", "방어 중심 발표 뒤 분노", "main")]
    body, fills = [], []
    for hid, desc, pref, which in hyps:
        line, fl = [f"{hid}  {desc}"], [None]
        for k in LAB:
            if hid == "H3" and k == "bert":
                line.append("해당 없음\n(부정 여부만 예측)")
                fl.append(None)
                continue
            r = row(T[k], pref)
            v, f = verdict_short(r["verdict"])
            if hid == "H1":
                ptxt = f"Holm p = {p_txt(r['p_holm'])}"
            elif v.startswith("효과 없음"):
                ptxt = f"TOST p = {r['p_tost_excess']:.3f}"
                v = "효과 없음과 동등"
            else:
                ptxt = f"{r['obs_mean'] * 100:+.1f}%p, p = {p_txt(r['p_main'])}"
            line.append(f"{v.splitlines()[0]}\n{ptxt}")
            fl.append(f)
        body.append(line)
        fills.append(fl)
    body.append(["H4, H5", "감성 라벨을 쓰지 않음", "", ""])
    fills.append([None] * 4)
    body[-1] = ["H4, H5  (글 수, 쟁점)", "세 라벨 모두 같음 (감성 라벨을 쓰지 않음)", "", ""]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    fig.subplots_adjust(left=0.01, right=0.99)
    draw_table(ax, ["가설", LAB["base"], LAB["bert"], LAB["kote"]], body, [3.0, 2.7, 2.7, 2.7], fills, row_h=1.0)
    ax.set_title("라벨링 방법을 바꿔도 가설 판정은 같았다", pad=12)
    note(fig, "KcELECTRA와 KOTE로 166,068건 전체를 다시 라벨링하고 상운의 검정을 그대로 다시 돌렸다. 사고 관련 여부와 쟁점은 Qwen 라벨로 고정하고 부정 여부만 바꿨다.\n"
              "KOTE의 H2는 효과가 ±5%p보다 작다는 동등성까지 유의했다. Qwen도 같은 방향(TOST p = 0.051, 3일·14일 창 0.034).", y=0.03)
    save(fig, "f06_robustness_verdicts")


# ---------------------------------------------------------------- f07 H1 라벨별 (강건성)

def f07_h1_by_label() -> None:
    H = {k: pd.read_csv(ST / k / "h5.csv").set_index("company") for k in LAB}
    fig, ax = plt.subplots(figsize=(10, 4.8))
    base_y = np.arange(len(CO))[::-1] * 1.0
    off = {"base": 0.22, "bert": 0.0, "kote": -0.22}
    for yi, co in zip(base_y, CO):
        vd = H["base"].loc[co, "mentions_drop_pct"]
        ax.plot([vd, vd], [yi - 0.36, yi + 0.36], color=GRAY_D, lw=3, solid_capstyle="butt", zorder=2)
        ax.text(vd, yi + 0.42, f"글 수 {vd:.0f}% 감소", ha="center", fontsize=9.5, color=MUTED)
        for k in LAB:
            r = H[k].loc[co]
            yy = yi + off[k]
            ax.plot([r["neg_drop_ci_lo"], r["neg_drop_ci_hi"]], [yy, yy], color=LAB_C[k], lw=1.4, zorder=3)
            ax.scatter(r["neg_drop_pct"], yy, s=60, color=LAB_C[k], edgecolor="white", linewidth=1.5, zorder=4)
            ax.text(r["neg_drop_ci_hi"] + 1.5, yy, f"{r['neg_drop_pct']:.1f}%", va="center", fontsize=9.5)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks(base_y)
    ax.set_yticklabels([CO_KO[c] for c in CO], fontsize=11.5)
    lo = min(H[k]["neg_drop_ci_lo"].min() for k in LAB)
    ax.set_xlim(np.floor(lo / 10) * 10 - 5, 112)
    ax.set_ylim(base_y.min() - 0.6, base_y.max() + 0.7)
    ax.set_xlabel("초기 7일 대비 나중 부정 비율 감소율 (%, 0보다 작으면 증가)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=LAB_C[k], label=LAB[k], markersize=7) for k in LAB]
              + [plt.Line2D([], [], color=GRAY_D, lw=3, label="글 수 감소율")],
              loc="upper left", bbox_to_anchor=(0, -0.14), ncol=4, fontsize=10)
    ax.set_title("부정 비율 감소 폭은 라벨마다 다르지만, 모두 글 수 감소에 한참 못 미친다", pad=22)
    ax.text(0, 1.02, "점은 부정 비율 감소율, 가로선은 95% 신뢰구간. D < 0(글 수가 더 많이 줄었다)은 세 라벨, 세 기업 모두 p < 0.001",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    note(fig, "쿠팡의 장기 부정 비율 변화는 Qwen 6% 감소(유의하지 않음), KcELECTRA 34% 증가, KOTE 12% 감소로 갈린다. "
              "그래서 쿠팡에 대해 '부정이 줄었다/늘었다'고 말하지 않는다.", y=-0.1)
    save(fig, "f07_h1_by_label")


# ---------------------------------------------------------------- f08 라벨별 수준 차이 (한계)

def f08_levels_by_label() -> None:
    a = pd.read_csv(JM / "full_agreement.csv")
    scopes = ["전체", "NNEWS", "BOBAE", "YOUTUBE", "BLOG", "KT", "LOTTECARD", "COUPANG"]
    names = {"전체": "전체", **PF_KO, **CO_KO}
    vals = {"base": [], "bert": [], "kote": []}
    for s in scopes:
        b = a[(a["model"] == "bert") & (a["scope"] == s)].iloc[0]
        k = a[(a["model"] == "kote") & (a["scope"] == s)].iloc[0]
        vals["base"].append(b["neg_rate_qwen"])
        vals["bert"].append(b["neg_rate_model"])
        vals["kote"].append(k["neg_rate_model"])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.array([0, 1.4, 2.4, 3.4, 4.4, 5.8, 6.8, 7.8])
    w = 0.27
    for i, k in enumerate(LAB):
        ax.bar(x + (i - 1) * (w + 0.02), np.array(vals[k]) * 100, w, color=LAB_C[k], label=LAB[k], zorder=2)
    for xi, s in zip(x, scopes):
        if s in ("BLOG", "KT"):
            for i, k in enumerate(LAB):
                v = vals[k][scopes.index(s)] * 100
                ax.text(xi + (i - 1) * (w + 0.02), v + 1.2, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([names[s] for s in scopes], fontsize=10)
    ax.text(2.9, -14, "플랫폼", ha="center", fontsize=10, color=MUTED, transform=ax.transData)
    ax.text(6.8, -14, "기업", ha="center", fontsize=10, color=MUTED, transform=ax.transData)
    ax.set_ylim(0, 98)
    ax.set_ylabel("부정으로 분류된 글 비율 (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, fontsize=10)
    k_b = a[(a["model"] == "bert") & (a["scope"] == "전체")].iloc[0]
    k_k = a[(a["model"] == "kote") & (a["scope"] == "전체")].iloc[0]
    ax.set_title("부정 비율의 수준은 라벨링 방법마다 다르다", pad=22)
    ax.text(0, 1.02, f"사고 관련 여부를 따지기 전 166,068건 전체. Qwen과 일치율 KcELECTRA {k_b['agree']:.2f} (κ {k_b['kappa']:.2f}), "
                     f"KOTE {k_k['agree']:.2f} (κ {k_k['kappa']:.2f})", transform=ax.transAxes, fontsize=10, color=MUTED)
    note(fig, "예: 블로그는 Qwen 33% 대 KcELECTRA 15%, KT는 Qwen 46% 대 KcELECTRA 59%. 기업 사이 순위도 라벨에 따라 바뀐다.\n"
              "그래서 본 연구는 기업 간 부정 비율 순위가 아니라, 같은 기업 안에서 일어난 변화와 두 지표의 차이를 해석한다.", y=-0.06)
    save(fig, "f08_levels_by_label")


def main() -> None:
    f01_method_compare()
    f02_gtest_vs_ordinary()
    f03_placebo()
    f04_verdict_table()
    f05_h1_drop()
    f06_robustness_matrix()
    f07_h1_by_label()
    f08_levels_by_label()


if __name__ == "__main__":
    main()
