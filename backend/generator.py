import json
import os
import random
from typing import List

from .prompt import SYSTEM, build_prompt
from .schema import Question
from .utils import chunk_text, extract_json, is_duplicate

MODEL_PATH = os.getenv("MODEL_PATH", "models/quizforge-q4.gguf")
MOCK = os.getenv("MOCK", "0") == "1"   # MOCK=1 lets you test the UI without a model

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        from llama_cpp import Llama
        _llm = Llama(model_path=MODEL_PATH, n_ctx=2048, verbose=False)
    return _llm


def _raw_generate(passage, qtype, difficulty, topic) -> str:
    if MOCK:
        n = random.randint(1, 10**6)
        q = {"questions": [{
            "type": qtype, "question": f"[mock {n}] Question about {topic}?",
            "options": ["A1", "B2", "C3", "D4"] if qtype == "mcq" else None,
            "answer": "A1" if qtype == "mcq" else "Sample answer.",
            "explanation": "Mock explanation.", "topic": topic, "difficulty": difficulty}]}
        return json.dumps(q)
    out = _get_llm().create_chat_completion(
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": build_prompt(passage, qtype, difficulty, topic)}],
        temperature=0.7, max_tokens=500)
    return out["choices"][0]["message"]["content"]


def parse_questions(raw: str) -> List[Question]:
    data = extract_json(raw)
    if not data:
        return []
    good = []
    for item in data.get("questions", []):
        try:
            good.append(Question(**item))
        except Exception:
            pass  # invalid question is dropped
    return good


def generate_paper(text, topics, n_mcq, n_descriptive, difficulty):
    chunks = chunk_text(text) or [text]
    plan = [("mcq", n_mcq), ("descriptive", n_descriptive)]
    levels = ["easy", "medium", "hard"]
    questions: List[Question] = []
    stats = {"tried": 0, "invalid": 0, "duplicate": 0}
    for qtype, count in plan:
        made, attempts = 0, 0
        while made < count and attempts < count * 4:
            attempts += 1
            stats["tried"] += 1
            topic = topics[len(questions) % len(topics)] if topics else "general"
            lvl = random.choice(levels) if difficulty == "mixed" else difficulty
            passage = chunks[(len(questions) + attempts) % len(chunks)]
            qs = parse_questions(_raw_generate(passage, qtype, lvl, topic))
            if not qs:
                stats["invalid"] += 1
                continue
            q = qs[0]
            if any(is_duplicate(q.question, old.question) for old in questions):
                stats["duplicate"] += 1
                continue
            questions.append(q)
            made += 1
    coverage = {}
    for q in questions:
        coverage[q.topic] = coverage.get(q.topic, 0) + 1
    return questions, coverage, stats
