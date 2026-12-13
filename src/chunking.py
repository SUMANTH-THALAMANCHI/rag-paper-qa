"""Pure-python chunking helpers (no heavy deps, unit-testable)."""
import re

def clean(text: str) -> str:
    text = text.replace("-\n", "")
    return re.sub(r"\s+", " ", text).strip()

def chunk_words(words, size, overlap):
    """Yield word windows of `size` with `overlap` words shared between neighbours."""
    assert 0 <= overlap < size
    step = size - overlap
    for i in range(0, len(words), step):
        window = words[i:i + size]
        if window:
            yield " ".join(window)
        if i + size >= len(words):
            break
