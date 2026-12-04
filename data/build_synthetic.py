"""Make medium/hard training data with Gemini (the "teacher") from Wikipedia passages.
Run in Kaggle (internet ON, secret GEMINI_API_KEY added):
    !pip install -q google-genai
    !python data/build_synthetic.py
It saves progress after every example. If it stops (rate limit, session end), run it again: it resumes.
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

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")   # if "model not found", pick a Flash model in AI Studio
PER_ARTICLE = 12
SLEEP = 6            # seconds between calls (free tier limits)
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

DIFF_GUIDE = {
    "easy": "Easy = recall of a fact stated directly in the passage.",
    "medium": "Medium = needs understanding: explain, compare, or apply an idea from the passage.",
    "hard": "Hard = needs analysis: reason about causes, consequences or trade-offs using the passage.",
}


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


def passages_for(title, rng):
    text = fetch_article(title)
    text = re.sub(r"==+[^=]+==+", "", text)          # remove section headings
    ps = [p for p in chunk_text(text, max_words=200) if 100 <= len(p.split()) <= 260]
    rng.shuffle(ps)
    return ps[:PER_ARTICLE]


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
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg:
                wait = 20 * (attempt + 1)
                print(f"  rate limited, waiting {wait}s")
                time.sleep(wait)
            else:
                print("  API error:", msg[:200])
                return None
    return None


def main():
    from google import genai
    client = genai.Client(api_key=get_key())
    rng = random.Random(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    done = set()
    if os.path.exists(RAW):
        for line in open(RAW):
            done.add(json.loads(line)["id"])

    tasks = []
    for title in TITLES:
        try:
            ps = passages_for(title, random.Random(title))
        except Exception as e:
            print("skip", title, e)
            continue
        for i, p in enumerate(ps):
            r = random.Random(f"{title}-{i}")
            qtype = "mcq" if r.random() < 0.6 else "descriptive"
            diff = r.choice(["easy", "medium", "medium", "hard", "hard"])
            tasks.append({"id": f"{title}-{i}", "title": title, "passage": p, "qtype": qtype, "diff": diff})
    print("tasks:", len(tasks), "already done:", len(done))

    with open(RAW, "a") as out:
        for n, t in enumerate(tasks):
            if t["id"] in done:
                continue
            prompt = build_prompt(t["passage"], t["qtype"], t["diff"], t["title"]) + "\n" + DIFF_GUIDE[t["diff"]]
            raw = ask_teacher(client, prompt)
            time.sleep(SLEEP)
            if not raw:
                continue
            data = extract_json(raw)
            try:
                q = Question(**data["questions"][0])
                assert q.type == t["qtype"] and q.difficulty == t["diff"]
                q.topic = t["title"]
            except Exception:
                print(f"[{n}] rejected")
                continue
            row = {"id": t["id"], "title": t["title"],
                   "system": SYSTEM,
                   "prompt": build_prompt(t["passage"], t["qtype"], t["diff"], t["title"]),
                   "completion": json.dumps({"questions": [q.model_dump()]})}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"[{n}/{len(tasks)}] ok {t['title']} {t['qtype']} {t['diff']}")

    # split by article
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
        for p in [f"{OUT_DIR}/sciq_test.jsonl", f"{OUT_DIR}/synthetic_test.jsonl"]:
            for line in open(p):
                f.write(line)
    print("synthetic train", len(train), "test", len(test), "| test_all.jsonl written")


if __name__ == "__main__":
    main()
