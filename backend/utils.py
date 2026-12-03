import io
import json
import re
from typing import List
from pypdf import PdfReader


def pdf_to_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def chunk_text(text: str, max_words: int = 220) -> List[str]:
    """Simple chunker: split on blank lines, then pack paragraphs up to max_words."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur, n = [], [], 0
    for p in paras:
        w = len(p.split())
        if cur and n + w > max_words:
            chunks.append(" ".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        chunks.append(" ".join(cur))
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
