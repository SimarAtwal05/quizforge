"""Automatic metrics on a predictions file.
    python eval/evaluate.py eval/pred_base.jsonl eval/pred_ft.jsonl
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.generator import parse_questions
from backend.utils import extract_json, is_duplicate


def score(path):
    n = json_ok = schema_ok = ans_match = dup = 0
    seen = []
    for line in open(path):
        r = json.loads(line)
        n += 1
        if extract_json(r["raw"]) is not None:
            json_ok += 1
        qs = parse_questions(r["raw"])
        if qs:
            schema_ok += 1
            q = qs[0]
            ref = json.loads(r["reference"])["questions"][0]
            if q.answer.strip().lower() == ref["answer"].strip().lower():
                ans_match += 1
            if any(is_duplicate(q.question, s) for s in seen):
                dup += 1
            seen.append(q.question)
    return {"examples": n, "json_valid_%": round(100 * json_ok / n, 1),
            "schema_valid_%": round(100 * schema_ok / n, 1),
            "answer_matches_reference_%": round(100 * ans_match / n, 1),
            "duplicate_%": round(100 * dup / n, 1)}


for p in sys.argv[1:]:
    print(p, score(p))
