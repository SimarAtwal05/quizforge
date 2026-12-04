"""Fast synthetic-data builder using RACE passages (no Wikipedia requests).

Run after build_race.py:
    python data/build_synthetic.py

Uses a small, reproducible sample of RACE passages and generates four
question examples per passage with Gemini. Progress is saved after each call.
"""
import json
import os
import random
import sys
import time

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.prompt import SYSTEM, build_prompt
from backend.schema import Question
from backend.utils import extract_json

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
PASSAGES_PER_LEVEL = 2       # 2 middle + 2 high = 4 Gemini calls
SLEEP = 15
MAX_RETRIES = 3
TEST_FRACTION = 0.15
OUT_DIR = "data/processed"
RAW = f"{OUT_DIR}/synthetic_race_raw.jsonl"

DIFF_GUIDE = (
    "Easy = recall of a fact stated in the passage. "
    "Medium = understanding: explain, compare or apply an idea. "
    "Hard = analysis: reason about causes, consequences or trade-offs."
)


def get_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    from kaggle_secrets import UserSecretsClient
    return UserSecretsClient().get_secret("GEMINI_API_KEY")


def usable_article(article):
    n = len(article.split())
    return 100 <= n <= 260


def sample_passages():
    """Reuse the RACE dataset already downloaded by build_race.py."""
    selected = []
    for level in ("middle", "high"):
        ds = load_dataset("ehovy/race", level, split="train")
        indices = list(range(len(ds)))
        random.Random(42 if level == "middle" else 43).shuffle(indices)
        seen = set()
        for idx in indices:
            article = ds[idx]["article"].strip()
            if not usable_article(article) or article in seen:
                continue
            seen.add(article)
            selected.append({
                "pid": f"race-{level}-{idx}",
                "topic": f"RACE {level}",
                "passage": article
            })
            if sum(x["pid"].startswith(f"race-{level}-") for x in selected) >= PASSAGES_PER_LEVEL:
                break
    return selected


def make_slots(seed):
    r = random.Random(seed)
    return [
        ("mcq", r.choice(["medium", "hard"])),
        ("descriptive", "easy"),
        ("descriptive", "medium"),
        ("descriptive", "hard")
    ]


def teacher_prompt(batch):
    sections = []
    for item in batch:
        slots = make_slots(item["pid"])
        lines = "\n".join(
            f"{i + 1}. type={qtype}, difficulty={difficulty}"
            for i, (qtype, difficulty) in enumerate(slots)
        )
        sections.append(
            f'PASSAGE_ID: {item["pid"]}\n'
            f'TOPIC: {item["topic"]}\n'
            f'PASSAGE:\n{item["passage"]}\n'
            f'Generate exactly four questions in this order:\n{lines}'
        )
    return (
        "Create exam questions grounded ONLY in the supplied passages. "
        "Do not use outside facts. For MCQs, provide exactly four distinct options "
        "and copy the answer exactly from one option. For descriptive questions, "
        "set options to null and provide a 2-4 sentence model answer. "
        f"{DIFF_GUIDE}\n\n"
        + "\n\n---\n\n".join(sections)
        + '\n\nReturn JSON only in this format: '
        '{"items":[{"pid":"PASSAGE_ID","questions":['
        '{"type":"mcq or descriptive","question":"...","options":["...","...","...","..."] or null,'
        '"answer":"...","explanation":"one sentence","difficulty":"easy or medium or hard"}]}]}'
    )


def ask_teacher(client, prompt):
    from google.genai import types
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM,
                    response_mime_type="application/json",
                    temperature=0.7
                )
            )
            return response.text
        except Exception as exc:
            msg = str(exc)
            if "PerDay" in msg or "limit: 0" in msg:
                print("Gemini daily quota exhausted. Stop here and retry after quota resets.")
                return None
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg:
                if attempt == MAX_RETRIES - 1:
                    print("Gemini is still rate-limiting after 3 attempts; skipping this batch.")
                    return None
                wait = 20 * (attempt + 1)
                print(f"Gemini rate limit; retrying in {wait}s.")
                time.sleep(wait)
            else:
                print("Gemini API error:", msg[:250])
                return None
    return None


def main(client=None):
    if client is None:
        from google import genai
        client = genai.Client(api_key=get_key())

    os.makedirs(OUT_DIR, exist_ok=True)

    done = set()
    if os.path.exists(RAW):
        with open(RAW, encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(json.loads(line)["pid"])
                except (json.JSONDecodeError, KeyError):
                    continue

    passages = sample_passages()
    pending = [p for p in passages if p["pid"] not in done]
    print(f"Model: {MODEL} | passages: {len(passages)} | remaining: {len(pending)}")

    with open(RAW, "a", encoding="utf-8") as out:
        for number, passage in enumerate(pending, start=1):
            prompt = teacher_prompt([passage])
            raw = ask_teacher(client, prompt)
            if not raw:
                continue
            data = extract_json(raw)
            items = data.get("items", []) if isinstance(data, dict) else []
            result = next((x for x in items if x.get("pid") == passage["pid"]), None)
            if not result:
                print(f"[{number}/{len(pending)}] no matching structured response")
                continue

            slots = make_slots(passage["pid"])
            kept = 0
            for (qtype, difficulty), item in zip(slots, result.get("questions", [])):
                try:
                    item["topic"] = passage["topic"]
                    question = Question(**item)
                    assert question.type == qtype
                    assert question.difficulty == difficulty
                except Exception:
                    continue

                row = {
                    "pid": passage["pid"],
                    "title": passage["topic"],
                    "system": SYSTEM,
                    "prompt": build_prompt(
                        passage["passage"], qtype, difficulty, passage["topic"]
                    ),
                    "completion": json.dumps(
                        {"questions": [question.model_dump()]},
                        ensure_ascii=False
                    )
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1

            out.flush()
            print(f"[{number}/{len(pending)}] {passage['pid']}: kept {kept}/4")
            time.sleep(SLEEP)

    rows = []
    if os.path.exists(RAW):
        with open(RAW, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

    # Hold out complete passages to avoid train/test leakage.
    passage_ids = sorted({row["pid"] for row in rows})
    random.Random(7).shuffle(passage_ids)
    n_test = max(1, int(len(passage_ids) * TEST_FRACTION)) if len(passage_ids) > 1 else 0
    test_ids = set(passage_ids[:n_test])
    train_rows = [row for row in rows if row["pid"] not in test_ids]
    test_rows = [row for row in rows if row["pid"] in test_ids]

    for name, part in (("synthetic_train", train_rows), ("synthetic_test", test_rows)):
        with open(f"{OUT_DIR}/{name}.jsonl", "w", encoding="utf-8") as handle:
            for row in part:
                handle.write(json.dumps(
                    {key: row[key] for key in ("system", "prompt", "completion")},
                    ensure_ascii=False
                ) + "\n")

    with open(f"{OUT_DIR}/test_all.jsonl", "w", encoding="utf-8") as out:
        for path in (
            f"{OUT_DIR}/sciq_test.jsonl",
            f"{OUT_DIR}/race_test.jsonl",
            f"{OUT_DIR}/synthetic_test.jsonl"
        ):
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    for line in handle:
                        out.write(line)

    print(
        f"synthetic train: {len(train_rows)} | synthetic test: {len(test_rows)} "
        "| test_all.jsonl written"
    )


if __name__ == "__main__":
    main()
