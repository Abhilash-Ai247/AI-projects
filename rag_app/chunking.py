"""Word-window chunking with overlap.
 
Splits on paragraph boundaries first, then packs paragraphs into ~chunk_size
word windows with overlap. Keeping paragraphs intact avoids cutting SQL syntax
blocks in half, which improves retrieval precision on this docs corpus.
"""
from __future__ import annotations
 
import re
 
 
def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]
 
 
def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    paras = _paragraphs(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
 
    for para in paras:
        words = para.split()
        # If a single paragraph exceeds the window, hard-split it.
        if len(words) > chunk_size:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            for i in range(0, len(words), chunk_size - overlap):
                chunks.append(" ".join(words[i : i + chunk_size]))
            continue
 
        if current_len + len(words) > chunk_size and current:
            chunks.append(" ".join(current))
            # carry an overlap tail into the next window
            tail = " ".join(current).split()[-overlap:] if overlap else []
            current = tail + words
            current_len = len(current)
        else:
            current.extend(words)
            current_len += len(words)
 
    if current:
        chunks.append(" ".join(current))
    return chunks