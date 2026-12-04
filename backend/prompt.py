"""One prompt format, used for BOTH training and inference. Do not change it after training."""
import json

SYSTEM = "You are an exam question writer. Reply with valid JSON only."


def build_prompt(passage: str, qtype: str, difficulty: str, topic: str) -> str:
    if qtype == "mcq":
        example = {"questions": [{
            "type": "mcq", "question": "<question text>",
            "options": ["<option 1>", "<option 2>", "<option 3>", "<option 4>"],
            "answer": "<the correct option, copied exactly>",
            "explanation": "<one sentence>", "topic": topic, "difficulty": difficulty}]}
        rules = ("Give exactly 4 options. Do not put letters like A) or B) in front of options. "
                 "The answer must be copied exactly from the options.")
    else:
        example = {"questions": [{
            "type": "descriptive", "question": "<question text>", "options": None,
            "answer": "<model answer in 2-4 sentences>",
            "explanation": "<one sentence>", "topic": topic, "difficulty": difficulty}]}
        rules = "Write a question that needs a short written answer."
    return (
        f"Passage:\n{passage.strip()}\n\n"
        f"Task: write 1 {qtype} question about '{topic}' at {difficulty} difficulty, "
        f"using only the passage.\n{rules}\n"
        f"Reply with JSON in exactly this format:\n{json.dumps(example)}"
    )