from typing import List
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from .export import to_docx
from .generator import generate_paper
from .schema import GenerateRequest, Question
from .utils import pdf_to_text

app = FastAPI(title="QuizForge API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 10 MB)")
    if file.filename.lower().endswith(".pdf"):
        text = pdf_to_text(data)
    else:
        text = data.decode("utf-8", errors="ignore")
    if len(text.split()) < 50:
        raise HTTPException(400, "Not enough text found in the file")
    return {"text": text}


@app.post("/generate")
def generate(req: GenerateRequest):
    if len(req.text.split()) < 50:
        raise HTTPException(400, "Text is too short")
    if req.n_mcq + req.n_descriptive < 1 or req.n_mcq + req.n_descriptive > 30:
        raise HTTPException(400, "Choose 1 to 30 questions")
    qs, coverage, stats = generate_paper(
        req.text, req.topics, req.n_mcq, req.n_descriptive, req.difficulty)
    return {"questions": [q.model_dump() for q in qs], "coverage": coverage, "stats": stats}


@app.post("/export")
def export(questions: List[Question], with_answers: bool = True):
    return Response(
        to_docx(questions, with_answers),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": "attachment; filename=paper.docx"})
