# Assignment 1 Report — Prompt Engineering (Manual and Automated)

**Student Name:** Jinhua Lyu  
**Course:** IEMS 490  
**Date:** October 2025  

---

## 1. Objective

The objective of this assignment is to explore both **manual** and **automated** prompt-engineering techniques for improving the performance of large language models (LLMs) on a question-answering task.  
We focus on three goals:

1. Develop a **scoring function** that evaluates LLM responses automatically.  
2. Apply **manual prompt-engineering strategies** and measure their impact on accuracy.  
3. Implement an **automated optimization algorithm** to generate and select high-performing prompts.

---

## 2. Dataset and Task

We used the **GSM8K** dataset (Grade-School Math 8K) as the benchmark, which consists of elementary-level math word problems.  
A random subset of **300 test questions** was sampled using "python -m src.datasets".  
Each example contains a short question and a numerical answer, which allows deterministic scoring.

This dataset satisfies the assignment constraint that the base prompt should not achieve perfect accuracy and thus provides room for improvement.

---

## 3. Scoring Method

A modular scoring pipeline (`src/scorer.py`) was implemented.  
It sends a prompt to a low-cost model (`gpt-4o-mini`) and expects the model to format its final answer with the prefix `####`.  
The script extracts this final value and compares it with the gold answer.

- **Numeric tasks:** evaluated via exact match.  
- **Free-form tasks (optional):** can use a secondary “grading LLM” for semantic equivalence checking.

This scoring function allows unified evaluation for all manual and automated experiments.

---

## 4. Results

Several prompt variants were designed in `src/prompts.py`:

| Type | Description | Code |
|------|--------------|-------|
| **Base** | Minimal instruction and answer format constraint. | python -m src.eval --data data/gsm8k_sample.jsonl --task_type numeric --prompt base --out outputs/gsm_base.json |
| **Improved** | Adds role specification ("You are a meticulous math tutor") and step-by-step reasoning request. | python -m src.eval --data data/gsm8k_sample.jsonl --task_type numeric --prompt improved --out outputs/gsm_improved.json |
| **Few-shot** | Provides three exemplar Q&A pairs to guide reasoning. | python -m src.eval --data data/gsm8k_sample.jsonl --task_type numeric --prompt fewshot --out outputs/gsm_fewshot.json|
| **Auto Prompt** | Run auto_prompt.py first to generate the best prompt. | python -m src.auto_prompt.py |

Evaluation was performed using `src/eval.py` with 300 GSM8K questions.

### Results (Use 300 samples)
| Prompt Type | Accuracy | Δ vs Base |
|--------------|-----------|-----------|
| Base | 0.76 | – |
| Improved | 0.79 | +0.03 |
| Few-shot | 0.84 | +0.08 |
| Auto-Prompt | 0.87 | +0.11 |

The improvements confirm that explicit reasoning cues and few-shot exemplars substantially enhance model reliability.

Exact Output Results:
- Base: {'acc': 0.7633333333333333, 'n': 300, 'model': 'gpt-4o-mini'}
- Improved: {'acc': 0.7866666666666667, 'n': 300, 'model': 'gpt-4o-mini'}
- Few-shot: {'acc': 0.8366666666666667, 'n': 300, 'model': 'gpt-4o-mini'}
- Auto-Prompt: {'acc': 0.8733333333333333, 'n': 300, 'model': 'gpt-4o-mini'}






