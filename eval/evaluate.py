"""Automatic metrics on a predictions file.
    python eval/evaluate.py eval/pred_base.jsonl eval/pred_ft.jsonl
answer_in_passage_% is a rough groundedness check for MCQs (answer words found in the passage).
It is a proxy, not proof. Back it up with the human rating.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.generator import parse_questions
from backend.utils import extract_json, is_duplicate


def words(s):
    return set(re.findall(r"\w+", s.lower()))


def passage_of(prompt):
    return prompt.split("Passage:\n", 1)[-1].split("\n\nTask:", 1)[0]


def wanted(prompt):
    m_t = re.search(r"write 1 (\w+) question", prompt)
    m_d = re.search(r"at (\w+) difficulty", prompt)
    return (m_t.group(1) if m_t else None, m_d.group(1) if m_d else None)


def score(path):
    n = json_ok = schema_ok = type_ok = diff_ok = dup = 0
    mcq_n = grounded = 0
    seen = []
    for line in open(path):
        r = json.loads(line)
        n += 1
        if extract_json(r["raw"]) is not None:
            json_ok += 1
        qs = parse_questions(r["raw"])
        if not qs:
            continue
        schema_ok += 1
        q = qs[0]
        want_type, want_diff = wanted(r["prompt"])
        type_ok += q.type == want_type
        diff_ok += q.difficulty == want_diff
        if q.type == "mcq":
            mcq_n += 1
            aw = words(q.answer)
            if aw and len(aw & words(passage_of(r["prompt"]))) / len(aw) >= 0.6:
                grounded += 1
        if any(is_duplicate(q.question, s) for s in seen):
            dup += 1
        seen.append(q.question)
    pct = lambda a, b: round(100 * a / b, 1) if b else 0.0
    return {"examples": n, "json_valid_%": pct(json_ok, n), "schema_valid_%": pct(schema_ok, n),
            "type_follows_request_%": pct(type_ok, n), "difficulty_label_follows_request_%": pct(diff_ok, n),
            "answer_in_passage_%(mcq)": pct(grounded, mcq_n), "duplicate_%": pct(dup, n)}


for p in sys.argv[1:]:
    print(p, score(p))
