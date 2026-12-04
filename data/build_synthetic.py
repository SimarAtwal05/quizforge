"""Make medium/hard training data with Gemini (the "teacher") from Wikipedia passages.
SMALL version: one Gemini call writes 4 questions (1 MCQ + 3 descriptive) for one passage. About 80 calls.
Saves progress after every call. If it stops, run it again and it resumes.
Wikipedia text is CC BY-SA. Questions are AI-generated. Say both in your README.
"""
import json
import os
import random
import re
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.prompt import SYSTEM, build_prompt
from backend.schema import Question
from backend.utils import chunk_text, extract_json

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")   # change if it says quota exceeded or not found
PER_ARTICLE = 2
SLEEP = 4
TEST_FRACTION = 0.15  # whole articles held out, so test passages are never seen in training
OUT_DIR = "data/processed"
RAW = f"{OUT_DIR}/synthetic_raw.jsonl"

TITLES = [
    "Artificial neural network", "Backpropagation", "Gradient descent", "Convolutional neural network",
    "Recurrent neural network", "Overfitting", "Decision tree learning", "Support vector machine",
    "Operating system", "Database normalization", "Computer network", "Binary search tree",
    "Sorting algorithm", "Hash table", "Dynamic programming", "Compiler",
    "Photosynthesis", "Cellular respiration", "DNA", "Plate tectonics", "Newton's laws of motion",
    "Thermodynamics", "Chemical bond", "Periodic table", "Electromagnetism", "Ecosystem",
    "Immune system", "Water cycle", "Industrial Revolution", "Supply and demand", "Inflation",
    "French Revolution", "Climate change", "Indian independence movement", "Democracy",
    "Probability theory", "Linear algebra", "Calculus", "Statistics", "Cryptography",
]

DIFF_GUIDE = ("Easy = recall of a fact stated in the passage. "
              "Medium = needs understanding: explain, compare or apply an idea. "
              "Hard = needs analysis: reason about causes, consequences or trade-offs.")


def get_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    from kaggle_secrets import UserSecretsClient
    return UserSecretsClient().get_secret("GEMINI_API_KEY")


def fetch_article(title):
    r = requests.get("https://en.wikipedia.org/w/api.php", timeout=30,
                     headers={"User-Agent": "quizforge-student-project/1.0"},
                     params={"action": "query", "prop": "extracts", "explaintext": 1,
                             "redirects": 1, "titles": title, "format": "json"})
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    return page.get("extract", "")


def passages_for(title):
    text = re.sub(r"==+[^=]+==+", "", fetch_article(title))
    paras = [p.strip() for p in text.split("\n") if len(p.split()) >= 15]   # Wikipedia uses single line breaks
    ps, cur = [], []
    for p in paras:
        cur.append(p)
        if sum(len(x.split()) for x in cur) >= 130:
            ps.append(" ".join(cur))
            cur = []
    ps = [p for p in ps if 100 <= len(p.split()) <= 260]
    random.Random(title).shuffle(ps)
    return ps[:PER_ARTICLE]


def make_slots(seed):
    r = random.Random(seed)
    return [("mcq", r.choice(["medium", "hard"])), ("descriptive", "easy"),
            ("descriptive", "medium"), ("descriptive", "hard")]


def teacher_prompt(passage, slots):
    lines = "\n".join(f"{i + 1}. type={t}, difficulty={d}" for i, (t, d) in enumerate(slots))
    return (
        f"Passage:\n{passage}\n\n"
        f"Write {len(slots)} different exam questions using only the passage, in this order:\n{lines}\n"
        f"{DIFF_GUIDE}\n"
        "For mcq: exactly 4 options, no letters like A) in front, and the answer copied exactly from the options. "
        "For descriptive: options must be null and the answer is a model answer in 2-4 sentences.\n"
        'Reply with JSON only: {"questions":[{"type":"mcq or descriptive","question":"...",'
        '"options":["...","...","...","..."] or null,"answer":"...","explanation":"one sentence",'
        '"difficulty":"easy or medium or hard"}]}'
    )


def ask_teacher(client, prompt):
    from google.genai import types
    for attempt in range(5):
        try:
            resp = client.models.generate_content(
                model=MODEL, contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM, response_mime_type="application/json", temperature=0.8))
            return resp.text
        except Exception as e:
            msg = str(e)
            if "PerDay" in msg or "limit: 0" in msg:
                print("  Daily quota for this model is used up. Try another model name or wait until tomorrow.")
                return None
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg:
                wait = 20 * (attempt + 1)
                print(f"  rate limited, waiting {wait}s")
                time.sleep(wait)
            else:
                print("  API error:", msg[:200])
                return None
    return None


def main(client=None):
    if client is None:
        from google import genai
        client = genai.Client(api_key=get_key())
    os.makedirs(OUT_DIR, exist_ok=True)

    done = set()
    if os.path.exists(RAW):
        for line in open(RAW):
            done.add(json.loads(line)["pid"])

    tasks = []
    for title in TITLES:
        try:
            ps = passages_for(title)
        except Exception as e:
            print("skip", title, e)
            continue
        for i, p in enumerate(ps):
            tasks.append({"pid": f"{title}-{i}", "title": title, "passage": p, "slots": make_slots(f"{title}-{i}")})
    print("model:", MODEL, "| passages:", len(tasks), "| already done:", len(done))

    with open(RAW, "a") as out:
        for n, t in enumerate(tasks):
            if t["pid"] in done:
                continue
            raw = ask_teacher(client, teacher_prompt(t["passage"], t["slots"]))
            time.sleep(SLEEP)
            data = extract_json(raw) if raw else None
            if not data:
                print(f"[{n}] no usable reply")
                continue
            kept = 0
            for (qtype, diff), item in zip(t["slots"], data.get("questions", [])):
                try:
                    item["topic"] = t["title"]
                    q = Question(**item)
                    assert q.type == qtype and q.difficulty == diff
                except Exception:
                    continue
                row = {"pid": t["pid"], "title": t["title"], "system": SYSTEM,
                       "prompt": build_prompt(t["passage"], qtype, diff, t["title"]),
                       "completion": json.dumps({"questions": [q.model_dump()]})}
                out.write(json.dumps(row) + "\n")
                kept += 1
            out.flush()
            print(f"[{n + 1}/{len(tasks)}] {t['title']}: kept {kept}/4")

    rows = [json.loads(l) for l in open(RAW)]
    titles = sorted({r["title"] for r in rows})
    random.Random(7).shuffle(titles)
    test_titles = set(titles[:max(1, int(len(titles) * TEST_FRACTION))])
    train = [r for r in rows if r["title"] not in test_titles]
    test = [r for r in rows if r["title"] in test_titles]
    for name, part in [("synthetic_train", train), ("synthetic_test", test)]:
        with open(f"{OUT_DIR}/{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps({k: r[k] for k in ("system", "prompt", "completion")}) + "\n")
    with open(f"{OUT_DIR}/test_all.jsonl", "w") as f:
        for p in [f"{OUT_DIR}/sciq_test.jsonl", f"{OUT_DIR}/race_test.jsonl", f"{OUT_DIR}/synthetic_test.jsonl"]:
            if os.path.exists(p):
                for line in open(p):
                    f.write(line)
    print("synthetic train", len(train), "test", len(test), "| test_all.jsonl written")


if __name__ == "__main__":
    main()
