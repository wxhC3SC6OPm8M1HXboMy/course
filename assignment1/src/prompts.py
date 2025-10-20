BASE_SUFFIX = (
    "\n\nOutput the final answer at the end with the prefix ####.\n"
    "For example: #### ANSWER"
)

def base_prompt(question: str) -> str:
    return f"Answer the following question.\n\nQuestion:\n{question}\n{BASE_SUFFIX}"

def improved_prompt(question: str) -> str:
    return (
        "You are a meticulous math tutor. Solve the problem step by step, "
        "keep the reasoning concise, and compute precisely.\n\n"
        f"Question:\n{question}\n{BASE_SUFFIX}"
    )

FEW_SHOTS = [
    ("If Tom has 3 apples and buys 2 more, how many apples?", "5"),
    ("What is 12 * 3?", "36"),
    ("A box has 10 pens, 3 are lost. How many left?", "7"),
]

def fewshot_prompt(question: str) -> str:
    parts = ["You are good at grade-school math. Provide only one final result."]
    for q, a in FEW_SHOTS:
        parts.append(f"Q: {q}\nA: #### {a}")
    parts.append(f"Q: {question}\nA:")
    parts.append(BASE_SUFFIX)
    return "\n\n".join(parts)

def cot_prompt(question: str) -> str:
    return (
        "Let's reason step by step and keep it short.\n\n"
        f"Question:\n{question}\n{BASE_SUFFIX}"
    )