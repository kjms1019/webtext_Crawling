"""processed/docs.csv로 수합 현황과 기초통계를 내어 docs/10_data_summary.md와 그림을 만든다.

먼저 scripts/flag_topic.py, scripts/merge_docs.py를 돌려 둔다. 결과 문서에는 집계값만 쓰고 원문, 작성자 해시는 넣지 않는다.
분석 대상은 relevant=1, 분석 구간(D-14 ~ D+180) 안, 중복이 아닌 행이다.

    python scripts/describe_data.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA, ROOT  # noqa: E402

DOC = ROOT / "docs" / "10_data_summary.md"
FIG = ROOT / "docs" / "figures"
CO_KO = {"COUPANG": "쿠팡", "KT": "KT", "LOTTECARD": "롯데카드"}
PF_KO = {"NNEWS": "뉴스 댓글", "BLOG": "블로그", "BOBAE": "보배드림", "YOUTUBE": "유튜브"}
PF_ORDER = ["NNEWS", "BLOG", "BOBAE", "YOUTUBE"]
CO_ORDER = ["KT", "LOTTECARD", "COUPANG"]
PHASES = [(-14, -1, "D-14 ~ D-1"), (0, 7, "D0 ~ D+7"), (8, 30, "D+8 ~ D+30"), (31, 90, "D+31 ~ D+90"),
          (91, 180, "D+91 ~ D+180")]
PF_COLOR = {"NNEWS": "#2f6fb5", "BLOG": "#2e9c6a", "BOBAE": "#d0752b", "YOUTUBE": "#b8417a"}
STOP = {"쿠팡", "KT", "롯데", "카드", "롯데카드", "케이티", "것", "수", "거", "등", "때", "더", "이", "그", "저", "안",
        "말", "좀", "뭐", "왜", "진짜", "정말", "너무", "그냥", "지금", "이번", "우리", "사람", "생각", "때문"}


def md_table(df: pd.DataFrame) -> str:
    """데이터프레임을 마크다운 표로 바꾼다."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt(n: float) -> str:
    """천 단위 쉼표를 붙인다."""
    return f"{int(n):,}"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """docs.csv 전체와 분석 대상 행을 돌려준다."""
    df = pd.read_csv(DATA / "processed" / "docs.csv", dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    for c in ["d_n", "in_window", "relevant", "is_ad", "mentions_skt"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    df["likes_n"] = pd.to_numeric(df["likes"], errors="coerce")
    df["len"] = df["text"].str.len()
    ana = df[(df["relevant"] == 1) & (df["in_window"] == 1) & (df["dup_of"] == "")]
    return df, ana


def collection_table(df: pd.DataFrame, ana: pd.DataFrame) -> str:
    """플랫폼 x 기업 수합 현황 표."""
    rows = []
    for pf in PF_ORDER:
        for co in CO_ORDER:
            g = df[(df.platform == pf) & (df.company == co)]
            if g.empty:
                continue
            a = ana[(ana.platform == pf) & (ana.company == co)]
            t = g["doc_type"].value_counts()
            rows.append([PF_KO[pf], CO_KO[co], fmt(t.get("post", 0)), fmt(t.get("comment", 0)), fmt(t.get("reply", 0)),
                         fmt(len(g)), fmt(len(a)), f"{len(a) / len(g):.0%}",
                         fmt(a.loc[a.author_hash != "", "author_hash"].nunique()),
                         f'{g["created_at"].min()[:10]} ~ {g["created_at"].max()[:10]}'])
    rows.append(["합계", "", fmt((df.doc_type == "post").sum()), fmt((df.doc_type == "comment").sum()),
                 fmt((df.doc_type == "reply").sum()), fmt(len(df)), fmt(len(ana)), f"{len(ana) / len(df):.0%}", "", ""])
    return md_table(pd.DataFrame(rows, columns=["플랫폼", "기업", "글", "댓글", "답글", "전체 행", "분석 대상", "비율",
                                                "작성자 수", "작성일 범위"]))


def phase_table(ana: pd.DataFrame) -> str:
    """기업 x 플랫폼별로 분석 대상 행이 시기마다 몇 %인지."""
    rows = []
    for co in CO_ORDER:
        for pf in PF_ORDER:
            g = ana[(ana.company == co) & (ana.platform == pf)]
            if g.empty:
                continue
            shares = [f'{g["d_n"].between(a, b).mean():.0%}' for a, b, _ in PHASES]
            rows.append([CO_KO[co], PF_KO[pf], fmt(len(g)), *shares])
    return md_table(pd.DataFrame(rows, columns=["기업", "플랫폼", "행", *[p[2] for p in PHASES]]))


def daily(ana: pd.DataFrame) -> pd.DataFrame:
    """기업 x 플랫폼 x D+n 하루 행 수 (빈 날은 0)."""
    idx = range(-14, 181)
    out = []
    for (co, pf), g in ana.groupby(["company", "platform"]):
        s = g["d_n"].value_counts().reindex(idx, fill_value=0)
        out.append(pd.DataFrame({"company": co, "platform": pf, "d_n": list(idx), "n": s.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def peak_table(day: pd.DataFrame) -> str:
    """하루 최고 행 수와 그 날, 반감 시점(정점 뒤 처음으로 정점의 절반 아래로 떨어진 날의 7일 평균 기준)."""
    rows = []
    for co in CO_ORDER:
        for pf in PF_ORDER:
            g = day[(day.company == co) & (day.platform == pf)].set_index("d_n")["n"]
            if g.empty:
                continue
            ma = g.rolling(7, center=True, min_periods=1).mean()
            peak = int(g.idxmax())
            after = ma.loc[peak:]
            half = after[after < ma.loc[peak] / 2]
            rows.append([CO_KO[co], PF_KO[pf], fmt(g.max()), f"D+{peak}" if peak >= 0 else f"D{peak}",
                         f"{g.loc[-14:-1].mean():.1f}", f"{g.loc[0:7].mean():.1f}", f"{g.loc[91:180].mean():.1f}",
                         f"{int(half.index[0]) - peak}일" if len(half) else "-"])
    return md_table(pd.DataFrame(rows, columns=["기업", "플랫폼", "하루 최고", "그 날", "D-14 ~ D-1 하루 평균",
                                                "D0 ~ D+7 하루 평균", "D+91 ~ D+180 하루 평균", "정점에서 반감까지"]))


def text_table(ana: pd.DataFrame) -> str:
    """플랫폼 x 문서 종류별 글자 수와 좋아요."""
    rows = []
    for pf in PF_ORDER:
        for dt in ["post", "comment", "reply"]:
            g = ana[(ana.platform == pf) & (ana.doc_type == dt)]
            if g.empty:
                continue
            lk = g["likes_n"].dropna()
            rows.append([PF_KO[pf], {"post": "글", "comment": "댓글", "reply": "답글"}[dt], fmt(len(g)),
                         fmt(g["len"].median()), fmt(g["len"].quantile(0.9)),
                         f"{lk.median():.0f}" if len(lk) else "-", f"{lk.mean():.1f}" if len(lk) else "-"])
    return md_table(pd.DataFrame(rows, columns=["플랫폼", "종류", "행", "글자 수 중앙값", "글자 수 90%", "좋아요 중앙값",
                                                "좋아요 평균"]))


def author_table(ana: pd.DataFrame) -> str:
    """작성자 집중도: 1인당 행 수, 상위 1% 작성자가 쓴 비율."""
    rows = []
    for pf in PF_ORDER:
        g = ana[(ana.platform == pf) & (ana.author_hash != "")]
        if g.empty:
            continue
        per = g["author_hash"].value_counts()
        top = per.head(max(1, len(per) // 100)).sum()
        rows.append([PF_KO[pf], fmt(len(per)), f"{per.mean():.2f}", fmt(per.max()), f"{top / len(g):.0%}",
                     f"{(per == 1).mean():.0%}"])
    return md_table(pd.DataFrame(rows, columns=["플랫폼", "작성자 수", "1인당 행", "최다 1인", "상위 1% 작성자 비중",
                                                "한 번만 쓴 작성자"]))


def mention_table(ana: pd.DataFrame) -> str:
    """다른 대상 기업, SKT를 함께 말한 비율."""
    rows = []
    for co in CO_ORDER:
        g = ana[ana.company == co]
        others = Counter(c for v in g["co_mention"] if v for c in v.split(";"))
        rows.append([CO_KO[co], fmt(len(g)), f'{(g["co_mention"] != "").mean():.1%}',
                     ", ".join(f"{CO_KO[c]} {n:,}" for c, n in others.most_common()) or "-",
                     f'{g["mentions_skt"].mean():.1%}'])
    return md_table(pd.DataFrame(rows, columns=["기업", "분석 대상 행", "다른 대상 기업 언급", "내역", "SKT 언급"]))


def event_table(ana: pd.DataFrame) -> str:
    """R1 대응 이벤트마다 전후 7일 행 수가 충분한지 (플랫폼별로 둘 다 30행 이상인 이벤트 수)."""
    path = DATA / "events" / "response_events.csv"
    if not path.exists():
        return "(events/response_events.csv 없음)"
    ev = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    ev["d_n"] = pd.to_numeric(ev["d_n"], errors="coerce")
    rows = []
    for co in CO_ORDER:
        e = ev[ev.company == co].dropna(subset=["d_n"])
        cells = [CO_KO[co], fmt(len(e)), fmt(e["d_n"].nunique())]
        for pf in PF_ORDER:
            g = ana[(ana.company == co) & (ana.platform == pf)]["d_n"]
            ok = sum(g.between(d - 7, d - 1).sum() >= 30 and g.between(d, d + 6).sum() >= 30 for d in e["d_n"].unique())
            cells.append(f"{ok} / {e['d_n'].nunique()}" if len(g) else "-")
        rows.append(cells)
    return md_table(pd.DataFrame(rows, columns=["기업", "이벤트", "발표일 수", *[PF_KO[p] for p in PF_ORDER]]))


def top_nouns(ana: pd.DataFrame, k: int = 15, sample: int = 20000) -> str:
    """기업별 분석 대상 행에서 많이 나온 명사 (기업당 최대 sample행 무작위 추출, 기업명 등 불용어 제외)."""
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    rows = []
    for co in CO_ORDER:
        g = ana[ana.company == co]
        g = g.sample(min(sample, len(g)), random_state=0)
        cnt: Counter[str] = Counter()
        for toks in kiwi.tokenize((g["title"] + " " + g["text"]).tolist()):
            cnt.update({t.form for t in toks if t.tag in ("NNG", "NNP") and len(t.form) > 1 and t.form not in STOP})
        rows.append([CO_KO[co], fmt(len(g)), ", ".join(f"{w}({n / len(g):.0%})" for w, n in cnt.most_common(k))])
    return md_table(pd.DataFrame(rows, columns=["기업", "읽은 행", "많이 나온 명사 (그 말이 나온 행의 비율)"]))


def plot_daily(day: pd.DataFrame) -> Path:
    """기업별 하루 행 수 그림 (플랫폼별 선, 로그 축, R1 발표일 표시)."""
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    ev_path = DATA / "events" / "response_events.csv"
    ev = pd.read_csv(ev_path, dtype=str, keep_default_na=False, encoding=CONFIG["encoding"]) if ev_path.exists() else None
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, co in zip(axes, CO_ORDER):
        if ev is not None:
            for d in pd.to_numeric(ev.loc[ev.company == co, "d_n"], errors="coerce").dropna().unique():
                ax.axvline(d, color="#bbbbbb", lw=0.8, zorder=0)
        for pf in PF_ORDER:
            g = day[(day.company == co) & (day.platform == pf)]
            if g.empty:
                continue
            ax.plot(g["d_n"], g["n"].rolling(3, center=True, min_periods=1).mean() + 1, lw=1.6,
                    color=PF_COLOR[pf], label=PF_KO[pf])
        ax.set_yscale("log")
        ax.set_title(f"{CO_KO[co]} (D0 = {CONFIG['companies'][co]['d0']})", loc="left", fontsize=11)
        ax.axvline(0, color="#444444", lw=1)
        ax.grid(axis="y", color="#eeeeee")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_ylabel("하루 행 수 + 1")
    axes[0].legend(ncol=4, frameon=False, loc="upper right", fontsize=9)
    axes[-1].set_xlabel("D0로부터 일수 (회색 세로선: R1 대응 발표일, 3일 이동평균)")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "daily_volume.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    """기초통계 문서와 그림을 만든다."""
    df, ana = load()
    day = daily(ana)
    fig = plot_daily(day)
    n_dup = (df["dup_of"] != "").sum()
    out_w = ((df["relevant"] == 1) & (df["in_window"] == 0)).sum()
    parts = [
        "# 수합 현황과 기초통계",
        "",
        f"`scripts/describe_data.py`가 만든 문서다 (직접 고치지 말고 스크립트를 다시 돌린다). 기준 데이터: 드라이브 "
        f"`processed/docs.csv` ({fmt(len(df))}행). D0는 R1 확정값(KT {CONFIG['companies']['KT']['d0']}, 롯데카드 "
        f"{CONFIG['companies']['LOTTECARD']['d0']}, 쿠팡 {CONFIG['companies']['COUPANG']['d0']}).",
        "",
        f"**분석 대상**은 주제 필터를 통과하고(relevant=1, [09_topic_filter.md](09_topic_filter.md)), 분석 구간 "
        f"D-14 ~ D+180 안이며, 중복(dup_of)이 아닌 행이다. 주제 필터에서 {fmt((df.relevant == 0).sum())}행, 구간 밖 "
        f"{fmt(out_w)}행, 중복 {fmt(n_dup)}행이 빠져 **{fmt(len(ana))}행**이 남는다.",
        "",
        "## 1. 수합 현황",
        "",
        collection_table(df, ana),
        "",
        "- 뉴스 댓글은 기사 본문을 모으지 않아 글이 0이다. 블로그는 글만 모았다.",
        "- 작성자 수는 분석 대상 행의 해시 기준이다. 플랫폼마다 해시 대상(닉네임, 채널 ID)이 달라 플랫폼끼리 겹치는 사람은 알 수 없다.",
        "",
        "## 2. 시기별 분포",
        "",
        "분석 대상 행이 각 시기에 몇 %인지. 뉴스는 D+30까지 하루 10개, 그 뒤 3개 기사를 모았고 유튜브는 기간 창이 뒤로 갈수록 넓어지므로, "
        "뒤쪽 비율은 수집 설계의 영향을 받는다. 전부를 모은 보배드림이 실제 관심의 흐름에 가장 가깝다.",
        "",
        phase_table(ana),
        "",
        "## 3. 하루 언급량",
        "",
        f"![기업별 하루 행 수]({fig.relative_to(DOC.parent).as_posix()})",
        "",
        peak_table(day),
        "",
        "- 정점에서 반감까지: 7일 이동평균이 정점의 절반 아래로 처음 떨어지기까지 걸린 날. 양 지표는 보배드림만 그대로 해석한다 "
        "([09_topic_filter.md](09_topic_filter.md) 1절). 블로그는 하루 100개 상한에 자주 닿아 정점과 반감이 의미가 없다.",
        "- 눈에 띄는 점 (2026-12-06 기준):",
        "  - 롯데카드는 정점이 두 번이다. D0(9/1 첫 공지)와 D+17(9/18 297만 명 유출 발표, 대표 사과).",
        "  - 쿠팡은 D0보다 D+9 ~ D+10(11/29 3,370만 계정 확대 발표)에 훨씬 크게 터졌다. 보배드림 쿠팡은 D0 ~ D+7에 관련 글이 "
        "거의 없고 정점이 D+38(12/28 보상안 발표)이다.",
        "  - KT는 D0 전에도 언급이 있다 (9/1 MBC 보도, 9/4 광명 소액결제 피해). 사고 전 기준선이 깨끗하지 않다.",
        "",
        "## 4. 글 길이와 반응",
        "",
        text_table(ana),
        "",
        "- 좋아요는 플랫폼마다 뜻이 다르다 (뉴스는 공감, 보배드림은 추천, 유튜브는 좋아요). 플랫폼끼리 직접 비교하지 않는다.",
        "",
        "## 5. 작성자 집중도",
        "",
        author_table(ana),
        "",
        "- 상위 1% 작성자 비중이 크면 소수의 반복 작성이 여론 지표를 끌고 갈 수 있다. 비율 지표를 낼 때 작성자당 1표로 다시 계산해 보는 "
        "민감도 확인을 권한다.",
        "",
        "## 6. 다른 기업과 SKT 언급 (RQ3 참고)",
        "",
        mention_table(ana),
        "",
        "## 7. 대응 이벤트별 표본 크기",
        "",
        "R1 대응 발표일마다 전 7일(D-7 ~ D-1)과 후 7일(D0 ~ D+6)에 분석 대상 행이 둘 다 30행 이상인 발표일 수. "
        "같은 날 발표는 하나로 센다.",
        "",
        event_table(ana),
        "",
        "- 보배드림은 KT, 롯데카드 글이 적어 이벤트 전후 비교는 쿠팡만 가능하다. 나머지 플랫폼은 대부분의 발표일에서 30행을 넘는다.",
        "",
        "## 8. 많이 나온 명사",
        "",
        top_nouns(ana),
        "",
        "- kiwipiepy 형태소 분석, 기업당 최대 2만 행 무작위 추출. 기업명과 흔한 말은 뺐다.",
        "",
        "## 다시 돌리는 법",
        "",
        "```bash",
        "set -a; source .env; set +a",
        "python scripts/flag_topic.py",
        "python scripts/merge_docs.py",
        "python scripts/describe_data.py",
        "```",
        "",
    ]
    DOC.write_text("\n".join(parts), encoding="utf-8")
    print(f"저장: {DOC}, {fig}")


if __name__ == "__main__":
    main()
