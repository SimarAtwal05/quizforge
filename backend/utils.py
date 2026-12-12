import io
import json
import re
from typing import List
from pypdf import PdfReader


def pdf_to_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def chunk_text(text: str, max_words: int = 220) -> List[str]:
    """Split text into chunks, including paragraphs longer than max_words."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current, current_count = [], [], 0
    for paragraph in paras:
        words = paragraph.split()
        pieces = [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
        for piece in pieces:
            piece_count = len(piece.split())
            if current and current_count + piece_count > max_words:
                chunks.append(" ".join(current))
                current, current_count = [], 0
            current.append(piece)
            current_count += piece_count
    if current:
        chunks.append(" ".join(current))
    return chunks


def extract_json(raw: str):
    """Pull the first JSON object out of model text. Returns None if it fails."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None


def _tokens(s: str):
    return set(re.findall(r"\w+", s.lower()))


def is_duplicate(a: str, b: str, thr: float = 0.7) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= thr
