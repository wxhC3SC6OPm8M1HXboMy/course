import os
import time
import json
import argparse
import random
from typing import List, Dict, Callable, Optional, Tuple
from pathlib import Path

from scorer import call_llm, score_file
from prompts import BASE_SUFFIX


# ----------------------------
# Paths
# ----------------------------
THIS_FILE = Path(__file__).resolve()
BASE_DIR = THIS_FILE.parent.parent          # assignment1/
DATA_DIR = BASE_DIR / "data"
OUT_DIR  = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------
# Meta-prompt (seed)
# ----------------------------
def build_seed_instruction(base_hint: Optional[str], last_acc: Optional[float]) -> str:
    seed = (
        "You are an expert prompt engineer for grade-school math.\n"
        "Your job is to WRITE A PROMPT TEMPLATE that maximizes task accuracy for a small, cheap LLM.\n"
        "Requirements:\n"
        "  - Include a clear ROLE and brief STEP-BY-STEP instruction.\n"
        "  - Ensure the template either contains '{{question}}' placeholder or clearly appends the question.\n"
        "  - End the template with this EXACT grading instruction so we can parse the final answer:\n"
        f"{BASE_SUFFIX}\n\n"
        "Return ONLY the prompt template text, with no extra commentary.\n"
    )
    if base_hint:
        seed += f"\nCurrent best template (to improve upon):\n---\n{base_hint}\n---\n"
    if last_acc is not None:
        seed += f"\nThe last template achieved measured accuracy of {last_acc:.3f}. Improve beyond this.\n"
    return seed


# ----------------------------
# Utilities
# ----------------------------
def validate_template(tpl: str) -> bool:
    """Ensure template contains the required suffix and is not empty."""
    if not tpl or not isinstance(tpl, str):
        return False
    # Must contain the grading suffix so scorer can parse #### ANSWER
    if BASE_SUFFIX.strip() not in tpl:
        return False
    return True


def normalize_template(tpl: str) -> str:
    """Trim, collapse excessive whitespace; keep content stable."""
    s = tpl.strip()
    # Avoid over-aggressive normalization to keep semantics
    return s


def propose_prompts(
    k: int,
    base_hint: Optional[str],
    last_acc: Optional[float],
    teacher_model: str = "gpt-4o",
    max_tokens: int = 300,
    max_retries: int = 3,
    retry_backoff: float = 2.0,
) -> List[str]:
    """Use a stronger teacher model to propose k candidate prompt templates."""
    seed_instruction = build_seed_instruction(base_hint, last_acc)
    candidates: List[str] = []
    for _ in range(k):
        for attempt in range(1, max_retries + 1):
            try:
                c = call_llm(seed_instruction, model=teacher_model, max_tokens=max_tokens).strip()
                candidates.append(c)
                break
            except Exception as e:
                if attempt == max_retries:
                    # If teacher fails repeatedly, fall back to base_hint or a minimal safe template
                    fallback = base_hint or f"Answer the following question.\n\nQuestion:\n{{question}}\n{BASE_SUFFIX}"
                    candidates.append(fallback)
                else:
                    time.sleep(retry_backoff * attempt)
    # Deduplicate and validate
    uniq = []
    seen = set()
    for c in candidates:
        c2 = normalize_template(c)
        if c2 not in seen and validate_template(c2):
            seen.add(c2)
            uniq.append(c2)
    # If all invalid, ensure at least one baseline
    if not uniq:
        uniq = [f"Answer the following question.\n\nQuestion:\n{{question}}\n{BASE_SUFFIX}"]
    return uniq[:k]  # keep at most k


def wrap_template(tpl: str) -> Callable[[str], str]:
    """Return a function that injects the question into the template."""
    def make(q: str) -> str:
        if "{{question}}" in tpl:
            return tpl.replace("{{question}}", q)
        # Append question explicitly if placeholder not found
        return f"{tpl}\n\nQuestion:\n{q}"
    return make


def search(
    data_path: str,
    task_type: str = "numeric",
    rounds: int = 2,
    beam: int = 6,
    eval_items: int = 120,
    teacher_model: str = "gpt-4o",
    student_model: str = "gpt-4o-mini",
    seed: int = 42,
    early_stop: bool = False,
) -> Dict:
    """OPRO-style search with teacher→student and explicit accuracy feedback."""
    random.seed(seed)

    best_tpl = f"Answer the following question.\n\nQuestion:\n{{question}}\n{BASE_SUFFIX}"
    best_acc = 0.0
    history = []

    for r in range(1, rounds + 1):
        # 1) Teacher proposes candidates based on last best + its measured acc
        cands = propose_prompts(
            k=beam,
            base_hint=best_tpl,
            last_acc=best_acc,
            teacher_model=teacher_model,
        )

        # 2) Student evaluates each candidate on a fixed eval subset size (first N)
        scored: List[Tuple[float, str]] = []
        for tpl in cands:
            make_prompt = wrap_template(tpl)
            res = score_file(
                data_path=data_path,
                make_prompt=make_prompt,
                model=student_model,
                task_type=task_type,
                max_items=eval_items,  # keep stable subset size
            )
            scored.append((res["acc"], tpl))

        # 3) Pick the best
        scored.sort(key=lambda x: x[0], reverse=True)
        round_best_acc, round_best_tpl = scored[0]
        improved = round_best_acc > best_acc

        best_acc, best_tpl = round_best_acc, round_best_tpl
        history.append(
            {"round": r, "best_acc": best_acc, "best_template": best_tpl, "beam": beam, "eval_items": eval_items}
        )
        print(f"[Round {r}] best_acc={best_acc:.3f} {'(improved)' if improved else '(no improvement)'}")

        if early_stop and not improved:
            print("[EarlyStop] No improvement this round; stopping early.")
            break

    return {"best_acc": best_acc, "best_template": best_tpl, "history": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR / "gsm8k_sample.jsonl"))
    ap.add_argument("--task_type", choices=["numeric", "free"], default="numeric")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--beam", type=int, default=6)
    ap.add_argument("--eval_items", type=int, default=50)
    ap.add_argument("--teacher_model", default="gpt-4o")
    ap.add_argument("--student_model", default="gpt-4o-mini")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--early_stop", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR / "auto_prompt_search.json"))
    args = ap.parse_args()

    result = search(
        data_path=args.data,
        task_type=args.task_type,
        rounds=args.rounds,
        beam=args.beam,
        eval_items=args.eval_items,
        teacher_model=args.teacher_model,
        student_model=args.student_model,
        seed=args.seed,
        early_stop=args.early_stop,
    )

    # Ensure output dir exists and save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Auto prompt search done. Saved to: {out_path}")


if __name__ == "__main__":
    main()