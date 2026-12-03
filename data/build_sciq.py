"""Convert SciQ into our instruction format.
SciQ questions are mostly fact recall from a support passage, so we label them 'easy'.
Medium/hard examples come from the synthetic step. Say this honestly in your report.
Run from repo root:  python data/build_sciq.py
"""
import json
import os
import random
import sys

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.prompt import SYSTEM, build_prompt

random.seed(42)
ds = load_dataset("allenai/sciq")
rows = []
for split in ["train", "validation", "test"]:
    for r in ds[split]:
        if not r["support"].strip():
            continue
        opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        random.shuffle(opts)
        out = {"questions": [{
            "type": "mcq", "question": r["question"], "options": opts,
            "answer": r["correct_answer"],
            "explanation": "Based on the passage.",
            "topic": "science", "difficulty": "easy"}]}
        rows.append({"system": SYSTEM,
                     "prompt": build_prompt(r["support"], "mcq", "easy", "science"),
                     "completion": json.dumps(out)})
random.shuffle(rows)
rows = rows[:600]
n_test = int(len(rows) * 0.1)
os.makedirs("data/processed", exist_ok=True)
for name, part in [("test", rows[:n_test]), ("train", rows[n_test:])]:
    with open(f"data/processed/sciq_{name}.jsonl", "w") as f:
        for r in part:
            f.write(json.dumps(r) + "\n")
print("train", len(rows) - n_test, "test", n_test)
