# backend/pipelines/chunk.py
import re

def _clean(text: str) -> str:
    # normalize whitespace and remove repeated blanks
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def simple_chunks(
    text: str,
    chunk_size: int = 1000,   # ≈ 150–200 words
    overlap: int = 150,       # keep some context
    min_chunk: int = 200
):
    """
    Split long text into overlapping chunks by characters, trying to break at
    sentence or newline boundaries when possible. No external globals.
    """
    text = _clean(text)
    if not text:
        return []

    n = len(text)
    i = 0
    out = []
    while i < n:
        end = min(i + chunk_size, n)
        # try to break nicely near the end
        window = text[i:end]
        # prefer sentence end or newline in the last 1/3 of the window
        cut = max(
            window.rfind("\n"),
            window.rfind(". "),
            window.rfind("? "),
            window.rfind("! "),
        )
        if cut >= int(len(window) * 2 / 3):
            end = i + cut + 1

        chunk = text[i:end].strip()
        if len(chunk) >= min_chunk or i == 0 or end == n:
            out.append(chunk)

        if end == n:
            break
        i = max(0, end - overlap)

    return out