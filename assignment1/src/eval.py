import argparse
from src.scorer import score_file
from src.prompts import base_prompt, improved_prompt, fewshot_prompt, cot_prompt

PROMPTS = {
    "base": base_prompt,
    "improved": improved_prompt,
    "fewshot": fewshot_prompt,
    "cot": cot_prompt,
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--task_type", choices=["numeric","free"], default="numeric")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--prompt", choices=list(PROMPTS.keys()), default="base")
    ap.add_argument("--max_items", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = score_file(
        data_path=args.data,
        make_prompt=PROMPTS[args.prompt],
        model=args.model,
        task_type=args.task_type,
        max_items=args.max_items,
        save_path=args.out
    )
    print(res)

if __name__ == "__main__":
    main()