"""Use RACE (public exam questions written by teachers) for MCQ training data. No API needed.
Difficulty is a PROXY label: RACE-middle (middle school exams) -> medium, RACE-high (high school exams) -> hard.
Say this in your report. RACE is for non-commercial research use.
Run from repo root:  python data/build_race.py
"""
import json
import os
import random
import sys

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.prompt import SYSTEM, build_prompt

random.seed(42)
N_TRAIN, N_TEST = 250, 30          # per level
LEVELS = {"middle": "medium", "high": "hard"}
OUT = "data/processed"


def usable(r):
    n = len(r["article"].split())
    opts = r["options"]
    return (80 <= n <= 300 and "_" not in r["question"] and len(opts) == 4
            and len({o.strip().lower() for o in opts}) == 4
            and all(len(o.split()) <= 25 for o in opts) and r["answer"] in "ABCD")


def make_rows(config, split, count, diff):
    ds = load_dataset("ehovy/race", config, split=split)
    idx = list(range(len(ds)))
    random.shuffle(idx)
    rows, seen = [], set()
    for i in idx:
        r = ds[i]
        if r["article"] in seen or not usable(r):   # one question per article = more variety
            continue
        seen.add(r["article"])
        ans = r["options"][ord(r["answer"]) - 65]
        out = {"questions": [{
            "type": "mcq", "question": r["question"].strip(), "options": [o.strip() for o in r["options"]],
            "answer": ans.strip(), "explanation": "Based on the passage.",
            "topic": "general", "difficulty": diff}]}
        rows.append({"system": SYSTEM,
                     "prompt": build_prompt(r["article"], "mcq", diff, "general"),
                     "completion": json.dumps(out)})
        if len(rows) == count:
            break
    return rows


os.makedirs(OUT, exist_ok=True)
train, test = [], []
for config, diff in LEVELS.items():
    train += make_rows(config, "train", N_TRAIN, diff)
    test += make_rows(config, "test", N_TEST, diff)
random.shuffle(train)
for name, part in [("race_train", train), ("race_test", test)]:
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for r in part:
            f.write(json.dumps(r) + "\n")
print("race train", len(train), "test", len(test))
