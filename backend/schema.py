import re
from typing import List, Literal, Optional
from pydantic import BaseModel, field_validator, model_validator

_LETTER = re.compile(r"^\s*[A-Da-d][\)\.:]\s+")


def _strip_letter(s: str) -> str:
    return _LETTER.sub("", s).strip()


class Question(BaseModel):
    type: Literal["mcq", "descriptive"]
    question: str
    options: Optional[List[str]] = None
    answer: str
    explanation: str = ""
    topic: str
    difficulty: Literal["easy", "medium", "hard"]

    @field_validator("question", "answer")
    @classmethod
    def not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("empty text")
        return v.strip()

    @field_validator("options")
    @classmethod
    def clean_options(cls, v):
        return [_strip_letter(o) for o in v] if v else v

    @model_validator(mode="after")
    def check_mcq(self):
        if self.type == "mcq":
            self.answer = _strip_letter(self.answer)
            if not self.options or len(self.options) != 4:
                raise ValueError("mcq needs exactly 4 options")
            if len(set(o.strip().lower() for o in self.options)) != 4:
                raise ValueError("options must be different")
            if self.answer.strip().lower() not in [o.strip().lower() for o in self.options]:
                raise ValueError("answer must be one of the options")
        return self


class GenerateRequest(BaseModel):
    text: str
    topics: List[str]
    n_mcq: int = 5
    n_descriptive: int = 2
    difficulty: Literal["easy", "medium", "hard", "mixed"] = "mixed"