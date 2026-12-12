from pathlib import Path
from datetime import datetime
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from .export import to_docx
from .generator import generate_paper
from .schema import GenerateRequest, Question
from .utils import pdf_to_text

app = FastAPI(title="QuizForge API")
MAX_FILE_BYTES = 10 * 1024 * 1024


@app.get("/health")
def health():
    return {"status": "ok", "application": "QuizForge"}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "File too large (maximum 10 MB).")

    filename = (file.filename or "").lower()
    try:
        if filename.endswith(".pdf"):
            text = pdf_to_text(data)
        elif filename.endswith(".docx"):
            from docx import Document
            import io
            doc = Document(io.BytesIO(data))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            for table in doc.tables:
                for row in table.rows:
                    text += "\n" + " | ".join(cell.text for cell in row.cells)
        elif filename.endswith(".txt"):
            text = data.decode("utf-8-sig", errors="ignore")
        else:
            raise HTTPException(415, "Supported formats: PDF, DOCX and TXT.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Could not read document: {exc}")

    if len(text.split()) < 50:
        raise HTTPException(
            400,
            "Not enough extractable text. If this is a scanned PDF, OCR is required."
        )
    return {"text": text, "word_count": len(text.split())}


@app.post("/generate")
def generate(req: GenerateRequest):
    if len(req.text.split()) < 50:
        raise HTTPException(400, "Text is too short (minimum 50 words).")
    if req.n_mcq + req.n_descriptive < 1 or req.n_mcq + req.n_descriptive > 30:
        raise HTTPException(400, "Choose between 1 and 30 questions in total.")
    try:
        qs, coverage, stats = generate_paper(
            req.text, req.topics, req.n_mcq, req.n_descriptive, req.difficulty
        )
    except FileNotFoundError as exc:
        raise HTTPException(500, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Question generation failed: {exc}")

    if not qs:
        raise HTTPException(
            500,
            "The model did not produce valid questions. Try a shorter document or different topics."
        )
    return {
        "questions": [q.model_dump() for q in qs],
        "coverage": coverage,
        "stats": stats
    }


@app.post("/export")
def export(questions: List[Question], with_answers: bool = True):
    content = to_docx(questions, with_answers)
    output_dir = Path("outputs/generated")
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_path = output_dir / f"question_paper_{stamp}.docx"
    saved_path.write_bytes(content)

    return Response(
        content,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{saved_path.name}"'}
    )
