"""PDFs -> page-aware chunks (jsonl). Chunks never cross pages, so page citations stay exact."""
import argparse, json
from pathlib import Path
from pypdf import PdfReader
from chunking import clean, chunk_words

def build(papers_dir="papers", size=200, overlap=40):
    chunks = []
    for pdf in sorted(Path(papers_dir).glob("*.pdf")):
        reader = PdfReader(str(pdf))
        for pno, page in enumerate(reader.pages, 1):
            words = clean(page.extract_text() or "").split()
            for text in chunk_words(words, size, overlap):
                chunks.append({"id": len(chunks), "paper": pdf.stem, "page": pno, "text": text})
    return chunks

def load_or_build(size=200, overlap=40, papers_dir="papers"):
    path = Path(f"data/chunks_{size}.jsonl")
    if path.exists():
        return [json.loads(l) for l in path.open()]
    chunks = build(papers_dir, size, overlap)
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    return chunks

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=40)
    a = ap.parse_args()
    cs = load_or_build(a.size, a.overlap)
    print(f"{len(cs)} chunks (size={a.size}, overlap={a.overlap})")
