
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompt import SYSTEM, build_prompt
from .schema import Question
from .utils import chunk_text, extract_json, is_duplicate
from huggingface_hub import snapshot_download

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_MODEL = os.getenv(
    "BASE_MODEL",
    "Qwen/Qwen2.5-1.5B-Instruct"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(env_name, default):
    path = Path(os.getenv(env_name, default))

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


HF_REPO_ID = os.getenv(
    "HF_REPO_ID",
    "Simar05/quizforge-adapter"
)

HF_TOKEN = os.getenv("HF_TOKEN")

ADAPTER_PATH = resolve_path(
    "ADAPTER_PATH",
    "models/quizforge-adapter"
)

OUTPUT_DIR = resolve_path(
    "OUTPUT_DIR",
    "outputs/generated"
)

MOCK = os.getenv("MOCK", "0") == "1"


# Explanation quality settings
MCQ_MIN_WORDS = 30
MCQ_MAX_RETRIES = 2
MCQ_REPAIR_TOKENS = 200

# Generation token limits
MCQ_MAX_TOKENS = 450
DESCRIPTIVE_MAX_TOKENS = 650


# --------------------------------------------------
# MODEL CACHE
# --------------------------------------------------

_tokenizer = None
_model = None


def _get_model():
    """
    Load the Qwen base model and trained LoRA adapter.
    The model is loaded only once per backend process.
    """

    global _tokenizer, _model, ADAPTER_PATH

    if _model is not None:
        return _tokenizer, _model

    if not ADAPTER_PATH.is_dir():
        print("Downloading QuizForge LoRA adapter...")

        downloaded_path = snapshot_download(
            repo_id=HF_REPO_ID,
            token=HF_TOKEN
        )

        ADAPTER_PATH = Path(downloaded_path)

    required_files = [
        "adapter_config.json",
        "adapter_model.safetensors"
    ]

    for filename in required_files:
        if not (ADAPTER_PATH / filename).is_file():
            raise FileNotFoundError(
                f"Missing adapter file: {filename}"
            )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = (
        torch.float16
        if device == "cuda"
        else torch.float32
    )

    print("\n" + "=" * 50)
    print("QUIZFORGE MODEL INITIALIZATION")
    print("=" * 50)

    print(f"Base model: {BASE_MODEL}")
    print(f"Adapter: {ADAPTER_PATH}")
    print(f"Device: {device}")
    print(f"Data type: {dtype}")

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        token=False
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    print("\nLoading base Qwen model...")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        token=False,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    print("\nLoading fine-tuned LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        is_trainable=False
    )

    model.eval()

    model.config.use_cache = True
    model.config.pad_token_id = tokenizer.pad_token_id

    _tokenizer = tokenizer
    _model = model

    print("\nQuizForge model loaded successfully!")
    print("=" * 50 + "\n")

    return _tokenizer, _model


# --------------------------------------------------
# LOW-LEVEL MODEL GENERATION
# --------------------------------------------------

def _generate_response(
    messages: list,
    max_new_tokens: int = 450,
    do_sample: bool = True
) -> str:
    """
    Generate a response using the cached model.
    """

    tokenizer, model = _get_model()

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    device = model.get_input_embeddings().weight.device

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    generation_args = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": 1.12,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
        "do_sample": do_sample
    }

    if do_sample:
        generation_args["temperature"] = 0.45
        generation_args["top_p"] = 0.85

    start_time = time.time()

    with torch.inference_mode():
        output = model.generate(**generation_args)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    print(
        f"[QuizForge] Generation took "
        f"{time.time() - start_time:.2f} seconds"
    )

    generated = output[0][input_ids.shape[-1]:]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True
    )


# --------------------------------------------------
# QUESTION GENERATION
# --------------------------------------------------

def _raw_generate(
    passage: str,
    qtype: str,
    difficulty: str,
    topic: str
) -> str:

    if MOCK:
        n = random.randint(1, 10**6)

        question = {
            "questions": [{
                "type": qtype,
                "question": f"[mock {n}] Question about {topic}?",
                "options": (
                    [
                        "Option one",
                        "Option two",
                        "Option three",
                        "Option four"
                    ] if qtype == "mcq" else None
                ),
                "answer": (
                    "Option one"
                    if qtype == "mcq"
                    else "Sample descriptive answer."
                ),
                "explanation": "Mock explanation.",
                "topic": topic,
                "difficulty": difficulty
            }]
        }

        return json.dumps(question)

    prompt = build_prompt(
        passage,
        qtype,
        difficulty,
        topic
    )

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt}
    ]

    max_tokens = (
        MCQ_MAX_TOKENS
        if qtype == "mcq"
        else DESCRIPTIVE_MAX_TOKENS
    )

    return _generate_response(
        messages,
        max_new_tokens=max_tokens,
        do_sample=True
    )


# --------------------------------------------------
# MCQ EXPLANATION QUALITY VALIDATION
# --------------------------------------------------

def _validate_mcq_explanation(explanation: str):
    """
    Check whether an MCQ explanation is informative,
    sufficiently detailed and complete.

    Returns:
        (True, reason) if valid.
        (False, reason) if invalid.
    """

    if not explanation or not explanation.strip():
        return False, "Explanation is empty."

    explanation = explanation.strip()

    words = re.findall(
        r"\b[\w'-]+\b",
        explanation
    )

    word_count = len(words)

    if word_count < MCQ_MIN_WORDS:
        return False, (
            f"Explanation too short: {word_count} words."
        )

    # Reject generic passage-based explanations
    generic_phrases = [
        "based on the passage",
        "according to the passage",
        "this statement is correct based on",
        "as mentioned in the passage",
        "the passage states that",
        "the passage explains that"
    ]

    lower_text = explanation.lower()

    for phrase in generic_phrases:
        if phrase in lower_text:
            return False, (
                f"Generic explanation detected: '{phrase}'."
            )

    # Reject incomplete or truncated explanations
    if not re.search(r'[.!?]["\']?$', explanation):
        return False, "Explanation appears incomplete."

    if explanation.endswith("...") or explanation.endswith("…"):
        return False, "Explanation appears truncated."

    # Check sentence count
    sentences = re.split(
        r'(?<=[.!?])\s+',
        explanation
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    if len(sentences) < 2:
        return False, "Explanation needs at least two sentences."

    return True, "Explanation passed quality checks."


# --------------------------------------------------
# MCQ EXPLANATION REGENERATION
# --------------------------------------------------

def _repair_mcq_explanation(
    passage: str,
    question: str,
    options: list,
    answer: str,
    previous_explanation: str,
    topic: str
) -> Optional[str]:
    """
    Regenerate only the explanation.
    The original question, options and answer remain unchanged.
    """

    repair_prompt = f"""
You are an expert exam educator.

Your task is to WRITE A BETTER EXPLANATION for an existing MCQ.

SOURCE PASSAGE:
{passage}

QUESTION:
{question}

OPTIONS:
{json.dumps(options, ensure_ascii=False)}

CORRECT ANSWER:
{answer}

TOPIC:
{topic}

PREVIOUS WEAK EXPLANATION:
{previous_explanation}

INSTRUCTIONS:

1. Write approximately 40-70 words.
2. Use 3-4 meaningful, complete sentences.
3. Explain WHY the given answer is correct.
4. Explain the underlying concept or working principle.
5. Include a relevant example or distinction when useful.
6. Make the explanation educational and beginner-friendly.
7. Do not simply repeat the answer.
8. Never write "Based on the passage" or similar generic phrases.
9. Do not change the question, options or correct answer.
10. Do not invent facts unsupported by the passage.
11. Finish every sentence properly.

Return ONLY valid JSON in this format:

{{
    "explanation": "Your improved explanation here."
}}
"""

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert educational explanation writer. "
                "Write informative and accurate explanations. "
                "Return valid JSON only."
            )
        },
        {
            "role": "user",
            "content": repair_prompt
        }
    ]

    try:
        raw = _generate_response(
            messages,
            max_new_tokens=MCQ_REPAIR_TOKENS,
            do_sample=False
        )

        data = extract_json(raw)

        if not isinstance(data, dict):
            return None

        explanation = data.get("explanation")

        if not isinstance(explanation, str):
            return None

        explanation = explanation.strip()

        is_valid, reason = _validate_mcq_explanation(
            explanation
        )

        if is_valid:
            return explanation

        print(
            f"[QuizForge] Repaired explanation rejected: {reason}"
        )

        return None

    except Exception as error:
        print(
            f"[QuizForge] Explanation repair failed: {error}"
        )

        return None


# --------------------------------------------------
# MCQ QUALITY CONTROL
# --------------------------------------------------

def _ensure_mcq_quality(
    question: Question,
    passage: str
) -> Optional[Question]:
    """
    Validate the MCQ explanation and retry if necessary.

    The question, options and answer are never modified.
    Only the explanation can be replaced.
    """

    explanation = question.explanation

    is_valid, reason = _validate_mcq_explanation(
        explanation
    )

    if is_valid:
        return question

    print(
        f"[QuizForge] Weak MCQ explanation detected: {reason}"
    )

    print("[QuizForge] Attempting explanation regeneration...")

    for attempt in range(1, MCQ_MAX_RETRIES + 1):

        print(
            f"[QuizForge] Explanation repair "
            f"attempt {attempt}/{MCQ_MAX_RETRIES}"
        )

        improved = _repair_mcq_explanation(
            passage=passage,
            question=question.question,
            options=question.options,
            answer=question.answer,
            previous_explanation=explanation,
            topic=question.topic
        )

        if improved:
            print(
                "[QuizForge] Explanation successfully improved!"
            )

            # Preserve every original question field
            return question.model_copy(
                update={"explanation": improved}
            )

        print(
            "[QuizForge] Explanation repair unsuccessful."
        )

    print(
        "[QuizForge] MCQ rejected due to poor explanation."
    )

    return None


# --------------------------------------------------
# PARSE GENERATED QUESTIONS
# --------------------------------------------------

def parse_questions(raw: str) -> List[Question]:

    data = extract_json(raw)

    if not isinstance(data, dict):
        return []

    good = []

    for item in data.get("questions", []):

        try:
            question = Question(**item)
            good.append(question)

        except Exception as error:
            print(
                f"[QuizForge] Invalid question structure: {error}"
            )
            continue

    return good


# --------------------------------------------------
# MAIN QUESTION PAPER GENERATOR
# --------------------------------------------------

def generate_paper(
    text,
    topics,
    n_mcq,
    n_descriptive,
    difficulty
):

    if not text or not text.strip():
        raise ValueError(
            "Uploaded document contains no readable text."
        )

    chunks = chunk_text(text) or [text]

    topics = [
        t.strip()
        for t in (topics or [])
        if t.strip()
    ]

    if not topics:
        topics = ["General"]

    plan = [
        ("mcq", int(n_mcq)),
        ("descriptive", int(n_descriptive))
    ]

    levels = ["easy", "medium", "hard"]

    questions: List[Question] = []

    stats = {
        "tried": 0,
        "invalid": 0,
        "duplicate": 0,
        "explanation_rejected": 0,
        "generated": 0
    }

    # --------------------------------------------------
    # GENERATE REQUESTED QUESTION TYPES
    # --------------------------------------------------

    for qtype, count in plan:

        made = 0
        attempts = 0

        while made < count and attempts < max(count * 5, 1):

            attempts += 1
            stats["tried"] += 1

            topic = topics[
                (len(questions) + attempts - 1) % len(topics)
            ]

            lvl = (
                random.choice(levels)
                if difficulty == "mixed"
                else difficulty
            )

            passage = chunks[
                (len(questions) + attempts - 1) % len(chunks)
            ]

            print(
                f"\n[QuizForge] Generating {qtype.upper()} "
                f"for topic: {topic}, difficulty: {lvl}"
            )

            try:
                raw = _raw_generate(
                    passage,
                    qtype,
                    lvl,
                    topic
                )

                qs = parse_questions(raw)

            except Exception as error:
                print(
                    f"[QuizForge] Generation failed: {error}"
                )

                stats["invalid"] += 1
                continue

            if not qs:
                stats["invalid"] += 1
                print("[QuizForge] Invalid JSON or empty output.")
                continue

            q = qs[0]

            # Validate requested question type and difficulty
            if q.type != qtype or q.difficulty != lvl:
                stats["invalid"] += 1
                continue

            # Validate MCQ options and answer
            if qtype == "mcq":

                if (
                    not q.options
                    or len(q.options) != 4
                    or q.answer not in q.options
                ):
                    stats["invalid"] += 1

                    print(
                        "[QuizForge] Invalid MCQ options or answer."
                    )

                    continue

                # Check and repair MCQ explanation
                if not MOCK:

                    improved_question = _ensure_mcq_quality(
                        q,
                        passage
                    )

                    if improved_question is None:
                        stats["explanation_rejected"] += 1
                        continue

                    q = improved_question

            # Avoid duplicate questions
            if any(
                is_duplicate(
                    q.question,
                    old.question,
                    thr=0.55
                )
                for old in questions
            ):
                stats["duplicate"] += 1

                print("[QuizForge] Duplicate question skipped.")

                continue

            questions.append(q)

            made += 1

            print(
                f"[QuizForge] Accepted question "
                f"{made}/{count} ({qtype})"
            )

    # --------------------------------------------------
    # GENERATION STATISTICS
    # --------------------------------------------------

    stats["generated"] = len(questions)

    # Calculate topic coverage
    coverage = {}

    for q in questions:
        coverage[q.topic] = coverage.get(q.topic, 0) + 1

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    payload = {
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "questions": [
            q.model_dump()
            for q in questions
        ],
        "coverage": coverage,
        "stats": stats
    }

    output_file = OUTPUT_DIR / f"quizforge_{stamp}.json"

    output_file.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("QUIZFORGE GENERATION REPORT")
    print("=" * 50)

    print(f"Attempted: {stats['tried']}")
    print(f"Invalid: {stats['invalid']}")
    print(f"Duplicates: {stats['duplicate']}")
    print(
        f"Poor explanations rejected: "
        f"{stats['explanation_rejected']}"
    )
    print(f"Successfully generated: {stats['generated']}")

    print(f"\nResults saved to: {output_file}")
    print("=" * 50 + "\n")

    return questions, coverage, stats
