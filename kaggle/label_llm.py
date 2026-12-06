"""Kaggle GPU(T4)에서 오픈소스 LLM으로 감성, 감정, 쟁점 라벨을 붙인다. 규칙은 docs/11_labeling_guide.md를 줄인 것이다.

    # 정답 600건으로 모델 비교 (몇 분)
    python label_llm.py --mode gold --model qwen
    # 전체 16.7만 행, GPU 2장에 반씩 (노트북에서 두 프로세스를 함께 띄운다)
    CUDA_VISIBLE_DEVICES=0 python label_llm.py --mode full --model qwen --shard 0/2
    CUDA_VISIBLE_DEVICES=1 python label_llm.py --mode full --model qwen --shard 1/2

- 입력: /kaggle/input/*/to_label.csv, gold_items.csv (scripts/export_for_kaggle.py가 만든다)
- 출력: OUT_DIR/{mode}_{model}_s{shard}_p{번호}.jsonl. 1,000건마다 저장한다.
- 이어받기: OUT_DIR과 /kaggle/input/* 아래에 이미 있는 jsonl의 key는 건너뛴다.
  세션이 끊기면 이전 버전의 Output을 새 노트북의 Input으로 붙이고 같은 명령을 다시 돌린다.
- --mock: GPU 없이 흐름만 점검한다 (모든 문항에 같은 답).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

MODELS = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "exaone": "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-AWQ",
    "qwen14": "Qwen/Qwen2.5-14B-Instruct-AWQ",
}
OUT_DIR = Path(os.environ.get("OUT_DIR", "/kaggle/working/out"))
CHUNK = 1000
CO_KO = {"COUPANG": "쿠팡", "KT": "KT", "LOTTECARD": "롯데카드"}
PF_KO = {"NNEWS": "뉴스 댓글", "BLOG": "블로그 글", "BOBAE": "커뮤니티(보배드림)", "YOUTUBE": "유튜브"}
TYPE_KO = {"post": "글", "comment": "댓글", "reply": "답글"}
SENT = {"neg": "부정", "neu": "중립", "pos": "긍정"}
EMO = {"anger": "분노", "fear": "불안과 공포", "cynic": "불신과 냉소", "other": "기타"}
ISSUE = {"blame": "책임 추궁", "comp": "보상", "fear": "불안과 2차 피해", "churn": "이탈",
         "suit": "소송", "apology": "사과 평가", "external": "외부 비난"}

SYSTEM = """너는 한국 기업 개인정보 유출 사고(KT 무단 소액결제와 해킹, 롯데카드 해킹, 쿠팡 개인정보 유출)에 대한 온라인 글을 분류한다.
글 하나를 읽고 아래 규칙대로 JSON 한 줄만 출력한다. 설명은 쓰지 않는다.

[r] 관련 여부. 이번 사고, 그 기업의 대응(사과, 보상, 탈퇴, 소송, 수사, 청문회, 과징금 등), 그로 인한 피해와 논란을 말하면 1.
사고와 무관한 정치 공방이나 밈("쎄쎄"), 뜻을 알 수 없는 짧은 반응("ㅋㅋ"), 사고가 한 줄 지나가는 다른 주제 글, 다른 기업 사고만 말하면 0.
r이 0이면 {"r":0}만 출력한다.

[s] 감성. 대상은 "이 기업과 이번 사고"다.
neg: 기업 비판, 욕, 비꼼, 불신, 사고로 인한 걱정과 피해 호소, 탈퇴나 해지를 했거나 하겠다.
neu: 사실 전달, 정보 정리, 단순 질문, 기업이 아니라 범인, 중국, 정부, 언론만 비난, 찬반이 비슷함.
pos: 기업 옹호, 칭찬, 대응을 좋게 평가, 사태를 별일 아니라고 봄, 기업 비판을 반박.
비꼼은 속뜻으로 판단한다 ("보상 5천원 감동이네 ㅋㅋ"는 neg).

[e] 감정. s가 neg일 때만, 가장 강한 하나. s가 neg가 아니면 "none".
anger: 화, 욕, 처벌과 책임 요구, 망해라. fear: 내 정보와 돈 걱정, 피해 경험, 확인 방법을 묻는 걱정.
cynic: 비꼼, 체념, "어차피", "또", 기업 말을 못 믿음. other: 실망, 슬픔, 감정 표현 없는 탈퇴 등.
욕이나 요구가 있으면 anger, 한숨과 비꼼이면 cynic. 동률이면 anger > fear > cynic.

[i] 쟁점. 글에서 실제로 말한 것만, 여러 개 가능, 없으면 [].
blame: 기업과 경영진의 책임, 관리 부실, 늑장 대응, 은폐 지적, 처벌, 과징금, 사퇴 요구.
comp: 보상 내용, 금액, 쿠폰, 이용권, 위약금 면제, 무이자 할부와 그 평가.
fear: 유출 여부 걱정, 스미싱, 스팸, 무단 결제, 명의도용, 확인과 예방 방법.
churn: 탈퇴, 해지, 번호이동, 불매, 다른 서비스로 옮김 (안 떠난다는 말도 포함).
suit: 집단소송, 손해배상 청구, 분쟁조정.
apology: 기업 사과를 언급하고 평가.
external: 기업 밖의 대상(범인, 중국, 정부, 국회, 언론, 정치인)을 이번 사고와 연결해 비난.

출력 예: {"r":1,"s":"neg","e":"cynic","i":["comp"]}"""

SHOTS = [
    ("쿠팡", "뉴스 댓글", "댓글", "쿠팡 보상안 발표", "", "쿠폰 5만원이 보상이냐 ㅋㅋ 탈퇴한다",
     '{"r":1,"s":"neg","e":"cynic","i":["comp","churn"]}'),
    ("KT", "유튜브", "댓글", "KT 해킹 용의자 검거", "", "범인 잡아서 강하게 처벌해라",
     '{"r":1,"s":"neu","e":"none","i":["external"]}'),
    ("롯데카드", "블로그 글", "글", "롯데카드 유출 조회 방법", "", "롯데카드 앱에서 유출 여부를 확인하는 방법을 정리했습니다. 재발급은 고객센터에서 신청하세요.",
     '{"r":1,"s":"neu","e":"none","i":["fear"]}'),
    ("쿠팡", "커뮤니티(보배드림)", "댓글", "쿠팡 불매", "", "다들 호들갑이다 난 계속 쓴다",
     '{"r":1,"s":"pos","e":"none","i":["churn"]}'),
    ("KT", "뉴스 댓글", "댓글", "KT 소액결제 피해", "", "ㅋㅋㅋㅋ",
     '{"r":0}'),
]


def user_msg(co: str, pf: str, dt: str, ctx: str, parent: str, text: str) -> str:
    """문항 하나를 프롬프트 본문으로 만든다."""
    lines = [f"기업: {co} / 플랫폼: {pf} / 종류: {dt}", f"맥락(기사, 영상, 본글 제목): {ctx or '-'}"]
    if parent:
        lines.append(f"상위 댓글: {parent}")
    lines.append(f"본문: {text}")
    return "\n".join(lines)


def messages(row: pd.Series) -> list[dict]:
    """시스템 규칙, 예시, 문항으로 대화를 만든다. 앞부분이 모든 문항에 같아 prefix caching이 된다."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for co, pf, dt, ctx, par, text, ans in SHOTS:
        msgs += [{"role": "user", "content": user_msg(co, pf, dt, ctx, par, text)},
                 {"role": "assistant", "content": ans}]
    msgs.append({"role": "user", "content": user_msg(CO_KO.get(row["company"], row["company"]),
                                                     PF_KO.get(row["platform"], row["platform"]),
                                                     TYPE_KO.get(row["doc_type"], row["doc_type"]),
                                                     row["ctx"], row["parent"], row["text"])})
    return msgs


def parse(out: str) -> dict:
    """모델 출력에서 JSON을 꺼내 한국어 라벨로 바꾼다. 실패하면 ok=0."""
    m = re.search(r"\{.*?\}", out, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    if not isinstance(d, dict) or d.get("r") not in (0, 1, "0", "1"):
        return {"ok": 0, "raw": out[:200]}
    if int(d["r"]) == 0:
        return {"ok": 1, "관련": "관련 없음", "감성": "", "감정": "", **{v: "" for v in ISSUE.values()}}
    s = SENT.get(d.get("s"), "")
    e = EMO.get(d.get("e"), "") if s == "부정" else ""
    issues = d.get("i") or []
    issues = issues if isinstance(issues, list) else []
    res = {"ok": int(bool(s)), "관련": "관련", "감성": s, "감정": e}
    res.update({v: "1" if k in issues else "0" for k, v in ISSUE.items()})
    return res


def find_input(name: str) -> str:
    """/kaggle/input/* 또는 현재 폴더에서 입력 파일을 찾는다."""
    hits = glob.glob(name) + glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def done_keys(tag: str) -> set[str]:
    """이미 라벨링한 key를 모은다 (현재 출력 폴더와 Input으로 붙인 이전 출력)."""
    keys: set[str] = set()
    for f in glob.glob(str(OUT_DIR / f"{tag}_*.jsonl")) + glob.glob(f"/kaggle/input/**/{tag}_*.jsonl", recursive=True):
        with open(f, encoding="utf-8") as fh:
            keys.update(json.loads(line)["key"] for line in fh if line.strip())
    return keys


class Engine:
    """vLLM 엔진. --mock이면 GPU 없이 고정 답을 돌려준다."""

    def __init__(self, model: str, mock: bool) -> None:
        self.mock = mock
        if mock:
            return
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=MODELS[model], dtype="half", quantization="awq", max_model_len=3072,
                       gpu_memory_utilization=0.90, enable_prefix_caching=True, trust_remote_code=True,
                       max_num_seqs=128)
        self.tok = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0.0, max_tokens=48, stop=["}"], include_stop_str_in_output=True)

    def run(self, convs: list[list[dict]]) -> list[str]:
        """대화 묶음을 생성한다."""
        if self.mock:
            return ['{"r":1,"s":"neg","e":"anger","i":["blame"]}'] * len(convs)
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        outs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


def evaluate(pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """정답과 비교해 칸마다 정확도와 F1을 낸다 (dev, test 따로).

    관련, 감성, 감정은 정답 클래스들에 대한 macro-F1, 쟁점은 1(해당)에 대한 F1이다.
    감성과 쟁점은 정답이 "관련"인 문항, 감정은 정답이 "부정"인 문항에서 잰다.
    모델이 관련 없음이라 하거나 해석에 실패해 빈칸이면 틀린 것으로 센다.
    """
    from sklearn.metrics import accuracy_score, f1_score

    m = gold.merge(pred, on="key", suffixes=("", "_p"), how="left").fillna("")
    rows = []
    for split in ["dev", "test", "all"]:
        g = m if split == "all" else m[m["split"] == split]
        for col, base in [("관련", None), ("감성", ("관련", "관련")), ("감정", ("감성", "부정")),
                          *[(v, ("관련", "관련")) for v in ISSUE.values()]]:
            sub = g if base is None else g[g[base[0]] == base[1]]
            if len(sub) == 0:
                continue
            y = sub[col].astype(str).replace("", "0" if col in ISSUE.values() else "")
            p = sub[f"{col}_p"].astype(str).replace("", "x")
            if col in ISSUE.values():
                f1 = f1_score(y, p, labels=["1"], average="macro", zero_division=0)
            else:
                f1 = f1_score(y, p, labels=sorted(set(y) - {""}), average="macro", zero_division=0)
            rows.append({"split": split, "칸": col, "n": len(sub), "accuracy": round(accuracy_score(y, p), 3),
                         "f1": round(f1, 3)})
    return pd.DataFrame(rows)


def main() -> None:
    """입력을 읽어 라벨링하고 jsonl로 저장한다. gold 모드면 정답과 비교한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gold", "full"], required=True)
    ap.add_argument("--model", choices=list(MODELS), default="qwen")
    ap.add_argument("--shard", default="0/1", help="i/n: n개로 나눈 것 중 i번째")
    ap.add_argument("--limit", type=int, default=0, help="앞 n건만 (점검용)")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(find_input("gold_items.csv" if a.mode == "gold" else "to_label.csv"), dtype=str,
                     keep_default_na=False)
    i, n = map(int, a.shard.split("/"))
    df = df.iloc[i::n]
    if a.limit:
        df = df.head(a.limit)
    tag = f"{a.mode}_{a.model}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    skip = done_keys(tag)
    todo = df[~df["key"].isin(skip)]
    print(f"[{tag} s{a.shard}] 전체 {len(df):,}, 이미 함 {len(df) - len(todo):,}, 남음 {len(todo):,}", flush=True)

    eng = Engine(a.model, a.mock) if len(todo) else None  # 다 했으면 모델을 올리지 않고 평가만 한다
    start, bad = time.time(), 0
    for k in range(0, len(todo), CHUNK):
        part = todo.iloc[k:k + CHUNK]
        outs = eng.run([messages(r) for _, r in part.iterrows()])
        path = OUT_DIR / f"{tag}_s{i}of{n}_p{int(time.time())}_{k // CHUNK:04d}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for key, out in zip(part["key"], outs):
                res = parse(out)
                bad += 1 - res["ok"]
                fh.write(json.dumps({"key": key, **res}, ensure_ascii=False) + "\n")
        done = k + len(part)
        rate = done / (time.time() - start)
        print(f"  {done:,}/{len(todo):,}  {rate:.1f}건/초  남은 시간 약 {(len(todo) - done) / rate / 3600:.1f}시간"
              f"  해석 실패 {bad}", flush=True)

    if a.mode == "gold":
        pred = pd.concat([pd.read_json(f, lines=True, dtype=False) for f in glob.glob(str(OUT_DIR / f"{tag}_*.jsonl"))])
        rep = evaluate(pred.drop_duplicates("key"), df)
        rep.to_csv(OUT_DIR / f"eval_{a.model}.csv", index=False)
        print(rep[rep["split"] != "all"].to_string(index=False))


if __name__ == "__main__":
    main()
