import io
from typing import List
from docx import Document
from .schema import Question


def to_docx(questions: List[Question], with_answers: bool = True) -> bytes:
    doc = Document()
    doc.add_heading("Question Paper", 0)
    for i, q in enumerate(questions, 1):
        doc.add_paragraph(f"Q{i}. {q.question}  [{q.topic} | {q.difficulty}]")
        if q.options:
            for letter, opt in zip("ABCD", q.options):
                doc.add_paragraph(f"   {letter}) {opt}")
    if with_answers:
        doc.add_page_break()
        doc.add_heading("Answer Key", 1)
        for i, q in enumerate(questions, 1):
            doc.add_paragraph(f"Q{i}. {q.answer}")
            if q.explanation:
                doc.add_paragraph(f"   Why: {q.explanation}")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
