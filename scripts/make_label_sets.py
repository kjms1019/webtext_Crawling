"""라벨링 정답 표본 600건을 뽑아 세 사람이 나눠 할 엑셀 파일을 만든다. 규칙은 docs/11_labeling_guide.md.

- 분석 대상(relevant=1, 분석 구간 안, 중복 아님)에서 플랫폼 x 기업 12칸마다 50건씩 무작위로 뽑는다.
- 칸마다 5건(모두 60건)은 세 사람 모두 라벨링하는 공통 문항이다 (일치도 계산용).
  나머지 45건은 15건씩 나눈다. 한 사람이 240건(공통 60 + 혼자 180)을 한다.
- 600건 중 204건(칸마다 17건)을 최종 평가용(test)으로, 나머지를 분류기 선택용(dev)으로 정해 둔다.
  세 사람 몫 모두 AI가 라벨링했다 (LABELER). 사람 정답이 없다는 점은 연구 한계로 보고한다.
  라벨링하는 사람에게는 알리지 않는다.
- 결과: DATA/labels/label_key.csv (문항과 원자료 연결, 배정, split), DATA/labels/라벨링_{이름}.xlsx

엑셀에는 원문이 들어가므로 깃에 올리지 않고 드라이브 labels/에만 둔다. 작성자 해시는 넣지 않는다.

    python scripts/make_label_sets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.schema import CONFIG, DATA  # noqa: E402

SEED = 20261206
PER_CELL = 50
SHARED_PER_CELL = 5
TEST_TOTAL = 200
CODERS = ["준모", "상운", "가은"]
# 누가 라벨링했나. 시간이 부족해 세 사람 몫 모두 AI로 라벨링했다 (2026-12-06 팀 결정, 연구 한계로 보고)
# 같은 시스템이 공통 문항에 두 번 투표하지 않도록 label_agreement.py가 시스템 단위로 묶는다
LABELER = {"준모": "Claude", "상운": "Claude", "가은": "가은 AI"}
OUT = DATA / "labels"
MAX_TEXT = 1500  # 블로그 글은 앞부분만 보여 준다
CO_KO = {"COUPANG": "쿠팡", "KT": "KT", "LOTTECARD": "롯데카드"}
PF_KO = {"NNEWS": "뉴스 댓글", "BLOG": "블로그", "BOBAE": "보배드림", "YOUTUBE": "유튜브"}
TYPE_KO = {"post": "글", "comment": "댓글", "reply": "답글"}

# 라벨 칸: (머리글, 허용 값). 허용 값이 없으면 자유 입력
LABEL_COLS = [
    ("관련", ["관련", "관련 없음"]),
    ("감성", ["부정", "중립", "긍정"]),
    ("감정", ["분노", "불안과 공포", "불신과 냉소", "기타"]),
    ("책임 추궁", ["1"]),
    ("보상", ["1"]),
    ("불안과 2차 피해", ["1"]),
    ("이탈", ["1"]),
    ("소송", ["1"]),
    ("사과 평가", ["1"]),
    ("외부 비난", ["1"]),
    ("메모", None),
]
INFO_COLS = ["문항", "플랫폼", "기업", "D+n", "종류", "맥락 (기사, 영상, 본글 제목)", "상위 댓글 (답글일 때)", "본문"]


def sample_items(docs: pd.DataFrame) -> pd.DataFrame:
    """플랫폼 x 기업마다 50건을 뽑아 배정과 split을 붙인다."""
    ana = docs[(docs["relevant"] == "1") & (docs["in_window"] == "1") & (docs["dup_of"] == "")
               & (docs["text"].str.strip().str.len() > 0)]
    parts = []
    for (pf, co), g in ana.groupby(["platform", "company"]):
        s = g.sample(PER_CELL, random_state=SEED).copy()
        s["assign"] = ["공통"] * SHARED_PER_CELL + [CODERS[i % 3] for i in range(PER_CELL - SHARED_PER_CELL)]
        parts.append(s)
    items = pd.concat(parts, ignore_index=True)
    test = items.groupby(["platform", "company"], group_keys=False).sample(frac=TEST_TOTAL / len(items),
                                                                           random_state=SEED)
    items["split"] = "dev"
    items.loc[test.index, "split"] = "test"
    items = items.sample(frac=1, random_state=SEED).reset_index(drop=True)  # 플랫폼, 기업 순서가 드러나지 않게 섞는다
    items.insert(0, "item_id", [f"L{i + 1:03d}" for i in range(len(items))])
    return items


def context(items: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """문항마다 맥락(글 제목)과 상위 댓글을 붙인다."""
    flags = pd.read_csv(DATA / "processed" / "topic_flags.csv", dtype=str, keep_default_na=False,
                        encoding=CONFIG["encoding"]).set_index(["company", "unit_id"])["unit_title"]
    key = pd.MultiIndex.from_frame(items[["company", "unit_id"]])
    items["ctx"] = flags.reindex(key).fillna("").to_numpy()
    items.loc[items["doc_type"] == "post", "ctx"] = items["title"]
    text_of = docs.drop_duplicates(["company", "doc_id"]).set_index(["company", "doc_id"])["text"]
    is_reply = items["doc_type"] == "reply"
    pkey = pd.MultiIndex.from_frame(items.loc[is_reply, ["company", "parent_id"]])
    items["parent_text"] = ""
    items.loc[is_reply, "parent_text"] = text_of.reindex(pkey).fillna("").str[:500].to_numpy()
    return items


def write_sheet(rows: pd.DataFrame, path: Path, coder: str) -> None:
    """한 사람 몫을 드롭다운이 있는 엑셀로 저장한다."""
    wb = Workbook()
    ws = wb.active
    ws.title = "라벨링"
    head = INFO_COLS + [c for c, _ in LABEL_COLS]
    ws.append(head)
    for r in rows.itertuples():
        body = r.text if len(r.text) <= MAX_TEXT else r.text[:MAX_TEXT] + " …(이하 생략)"
        ws.append([r.item_id, PF_KO[r.platform], CO_KO[r.company], int(r.d_n), TYPE_KO[r.doc_type], r.ctx,
                   r.parent_text, body] + [""] * len(LABEL_COLS))
    n = len(rows) + 1
    widths = [7, 10, 9, 6, 6, 40, 30, 80] + [11, 8, 13, 9, 7, 10, 7, 7, 9, 9, 20]
    for i, w in enumerate(widths):
        ws.column_dimensions[ws.cell(1, i + 1).column_letter].width = w
    fill_info, fill_label = PatternFill("solid", fgColor="EDEDED"), PatternFill("solid", fgColor="FFF2CC")
    for j, h in enumerate(head, 1):
        c = ws.cell(1, j)
        c.font = Font(bold=True)
        c.fill = fill_label if j > len(INFO_COLS) else fill_info
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for row in ws.iter_rows(min_row=2, max_row=n):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for j, (name, allowed) in enumerate(LABEL_COLS, len(INFO_COLS) + 1):
        if not allowed:
            continue
        col = ws.cell(1, j).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True,
                            showErrorMessage=True, error=f"{name}: {', '.join(allowed)} 중에서 고르세요")
        dv.add(f"{col}2:{col}{n}")
        ws.add_data_validation(dv)
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{ws.cell(1, len(head)).column_letter}{n}"

    guide = wb.create_sheet("규칙 요약")
    for line in [
        f"라벨링 담당: {coder} ({len(rows)}건). 자세한 규칙은 깃 docs/11_labeling_guide.md",
        "",
        "1. 관련: 이번 사고나 이 기업의 대응에 대한 말이면 '관련'. 아니면 '관련 없음'을 고르고 나머지 칸은 비운다.",
        "2. 감성: 이 기업과 이번 사고를 글쓴이가 어떻게 보는지. 기업 비판, 비꼼, 불신, 피해 호소, 걱정, 이탈은 부정.",
        "   정보 전달, 단순 질문, 기업과 상관없는 대상(범인, 중국, 정부, 언론)만 비난하면 중립. 기업 옹호, 칭찬, 사태를 별일 아니라고 보면 긍정.",
        "3. 감정: 감성이 부정일 때만 고른다. 가장 강한 하나.",
        "   분노: 욕, 화, 처벌과 책임 요구 / 불안과 공포: 내 정보 걱정, 피해 경험, 확인 방법 질문",
        "   불신과 냉소: 비꼼, 체념, '어차피', '또', 기업 말을 못 믿음 / 기타: 실망, 슬픔, 그 밖",
        "4. 쟁점: 해당하면 1, 아니면 비운다. 여러 개 가능. 관련이면 감성과 상관없이 표시한다.",
        "   책임 추궁: 처벌, 과징금, 경영진 책임, 관리 부실 지적",
        "   보상: 보상 금액, 쿠폰, 위약금 면제, 보상의 적정성",
        "   불안과 2차 피해: 내 정보 걱정, 스미싱, 결제 피해, 확인 방법",
        "   이탈: 탈퇴, 해지, 번호이동, 불매, 갈아탔다",
        "   소송: 집단소송, 손해배상 청구, 분쟁조정",
        "   사과 평가: 기업 사과를 언급하고 평가함 (진정성 없다, 늦었다, 사과는 했네)",
        "   외부 비난: 기업 밖의 대상(범인, 중국, 정부, 국회, 언론, 정치인)을 이 사고와 연결해 비난함",
        "5. 맥락 칸(기사, 영상 제목, 상위 댓글)을 보고 판단해도 된다. 검색해서 찾아보지는 않는다.",
        "6. 공통 문항이 섞여 있으니 다른 사람과 상의하지 않고 혼자 판단한다.",
        "7. 애매하면 가장 그럴듯한 쪽을 고르고 메모 칸에 이유를 짧게 적는다.",
        "8. 이 파일에는 원문이 있으니 단톡방이나 외부에 올리지 않는다. 다 하면 드라이브 labels/done/ 에 올린다.",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 120
    wb.save(path)


def main() -> None:
    """표본을 뽑아 key 파일과 세 사람의 엑셀을 만든다."""
    docs = pd.read_csv(DATA / "processed" / "docs.csv", dtype=str, keep_default_na=False, encoding=CONFIG["encoding"])
    items = context(sample_items(docs), docs)
    OUT.mkdir(parents=True, exist_ok=True)
    key_cols = ["item_id", "platform", "company", "doc_id", "doc_type", "unit_id", "d_n", "assign", "split"]
    items[key_cols].to_csv(OUT / "label_key.csv", index=False, encoding=CONFIG["encoding"])
    for coder in CODERS:
        rows = items[items["assign"].isin(["공통", coder])].sort_values("item_id")
        write_sheet(rows, OUT / f"라벨링_{coder}.xlsx", coder)
        print(f"{coder}: {len(rows)}건 (공통 {(rows['assign'] == '공통').sum()})")
    print(items.groupby(["platform", "company", "split"]).size().unstack().to_string())
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
