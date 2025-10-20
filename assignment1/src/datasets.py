import os, json, random
from datasets import load_dataset

def sample_gsm8k(n: int = 300, seed: int = 42, out_path: str = "data/gsm8k_sample.jsonl") -> str:
    ds = load_dataset("openai/gsm8k", "main")["test"]
    rnd = random.Random(seed)
    rows = rnd.sample(list(ds), k=n)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            # r["question"], r["answer"] (gold)
            f.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")
    return out_path

if __name__ == "__main__":
    print(sample_gsm8k())