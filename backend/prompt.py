
"""Prompt format used for QuizForge inference."""

import json

SYSTEM = (
    "You are an expert exam question writer and educator. "
    "Generate accurate, detailed, educational questions, answers, "
    "and explanations. Every explanation must teach the underlying "
    "concept instead of merely repeating the answer. "
    "Reply with valid JSON only."
)


def build_prompt(passage: str, qtype: str, difficulty: str, topic: str) -> str:

    if qtype == "mcq":
        example = {
            "questions": [{
                "type": "mcq",
                "question": "<question text>",
                "options": [
                    "<option 1>",
                    "<option 2>",
                    "<option 3>",
                    "<option 4>"
                ],
                "answer": "<correct option copied exactly>",
                "explanation": (
                    "<Write a meaningful explanation in approximately "
                    "4-5 complete sentences. Explain why the correct "
                    "answer is right, describe the underlying concept "
                    "and how it works, and include a relevant example "
                    "or distinction wherever useful.>"
                ),
                "topic": topic,
                "difficulty": difficulty
            }]
        }

        rules = (
            "Give exactly 4 distinct options. Do not put letters like A) "
            "or B) before options. The answer must be copied exactly from "
            "the options.\n\n"

            "MCQ EXPLANATION QUALITY RULES (VERY IMPORTANT):\n"
            "1. Write approximately 4-5 meaningful, complete sentences "
            "(around 40-70 words).\n"
            "2. Explain WHY the selected answer is correct instead of "
            "simply repeating the answer.\n"
            "3. Explain the underlying concept, its purpose, working "
            "principle, or important characteristics.\n"
            "4. Include a relevant example or practical application "
            "where appropriate.\n"
            "5. Explain why other options are incorrect only when "
            "doing so adds educational value.\n"
            "6. Make the explanation understandable to a beginner "
            "studying the topic for the first time.\n"
            "7. Never write generic explanations such as "
            "'Based on the passage', 'According to the passage', "
            "or 'The correct answer is'.\n"
            "8. Never provide a one-line explanation or merely "
            "rephrase the correct option.\n"
            "9. Every MCQ must have an informative explanation "
            "regardless of its difficulty level."
        )

    else:
        example = {
            "questions": [{
                "type": "descriptive",
                "question": "<question text>",
                "options": None,
                "answer": (
                    "<Write a detailed answer in 5-7 meaningful lines. "
                    "Explain the concept, important points and relevant "
                    "examples.>"
                ),
                "explanation": (
                    "<Provide additional clarification in 4-5 complete "
                    "sentences, explaining the concept in greater depth.>"
                ),
                "topic": topic,
                "difficulty": difficulty
            }]
        }

        rules = (
            "Write a question requiring a detailed written answer.\n"
            "IMPORTANT: The answer must contain at least 5-7 meaningful "
            "lines, covering the concept, its important points, working "
            "or process where relevant, and an example where appropriate. "
            "Avoid unnecessarily repeating information.\n\n"

            "DESCRIPTIVE EXPLANATION RULES:\n"
            "1. Provide an additional explanation of 4-5 complete "
            "sentences or more when the concept requires it.\n"
            "2. Explain important technical details and underlying "
            "principles.\n"
            "3. Include relevant examples, applications, and "
            "clarifications wherever useful.\n"
            "4. Do not unnecessarily shorten the answer or explanation.\n"
            "5. Maintain the existing detailed educational quality."
        )

    return (
        f"Passage:\n{passage.strip()}\n\n"
        f"Task: Write 1 {qtype} question about '{topic}' "
        f"at {difficulty} difficulty, using only the passage.\n"
        f"{rules}\n\n"
        "ACCURACY AND QUALITY REQUIREMENTS:\n"
        "Use the passage as the primary source of information. "
        "Explanations must be factually accurate and consistent "
        "with the correct answer. Explain concepts in your own "
        "words rather than copying generic phrases. Do not invent "
        "unsupported facts or information.\n\n"
        "Reply with valid JSON in exactly this format:\n"
        f"{json.dumps(example)}"
    )
