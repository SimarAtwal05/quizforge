"""One prompt format, used for BOTH training and inference. Do not change it after training."""

SYSTEM = "You are an exam question writer. Reply with valid JSON only."


def build_prompt(passage: str, qtype: str, difficulty: str, topic: str) -> str:
    return (
        f"Passage:\n{passage.strip()}\n\n"
        f"Task: write 1 {qtype} question.\n"
        f"Topic: {topic}\n"
        f"Difficulty: {difficulty}\n"
        'Reply as JSON: {"questions":[{"type":"mcq|descriptive","question":"...",'
        '"options":["A","B","C","D"] or null,"answer":"...","explanation":"...",'
        '"topic":"...","difficulty":"easy|medium|hard"}]}'
    )
