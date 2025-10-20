import os, re, json, time
from typing import Callable, Dict, List
from openai import OpenAI

CLIENT = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
ANS_RE = re.compile(r"####\s*(.+)", re.IGNORECASE)

def call_llm(prompt: str, model: str = "gpt-4o-mini", max_tokens: int = 300) -> str:
    resp = CLIENT.chat.completions.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()

# def call_llm(prompt, model="gpt-4o-mini", max_tokens=300):
#     return "#### 42"  # fake output for testing

def parse_final_answer(text: str) -> str:
    m = ANS_RE.search(text)
    return m.group(1).strip() if m else ""

def _normalize_number(s: str) -> str:
    s = s.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    return nums[-1] if nums else s.strip()

def exact_numeric_match(pred: str, gold: str) -> bool:
    p = _normalize_number(pred)
    g = _normalize_number(gold)
    return p == g

def score_file(
    data_path: str,
    make_prompt: Callable[[str], str],
    model: str = "gpt-4o-mini",
    task_type: str = "numeric",
    max_items: int | None = None,
    save_path: str | None = None
) -> Dict:
    items = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    if max_items:
        items = items[:max_items]

    logs: List[Dict] = []
    correct = 0
    for i, ex in enumerate(items, 1):
        prompt = make_prompt(ex["question"])
        raw = call_llm(prompt, model=model)
        pred = parse_final_answer(raw)
        ok = exact_numeric_match(pred, ex["answer"]) if task_type == "numeric" else False
        correct += int(ok)
        logs.append({"q": ex["question"], "gold": ex["answer"], "raw": raw, "pred": pred, "ok": ok})
        if i % 25 == 0:
            time.sleep(1)

    acc = correct / len(items) if items else 0.0
    result = {"acc": acc, "n": len(items), "model": model}
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump({"result": result, "logs": logs}, f, ensure_ascii=False, indent=2)
    return result