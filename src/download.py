"""Download the arXiv PDFs listed in papers.json into papers/ (PDFs are NOT committed)."""
import json, os, time, requests
from pypdf import PdfReader

def main(out="papers"):
    papers = json.load(open("papers.json"))
    os.makedirs(out, exist_ok=True)
    for name, aid in papers.items():
        path = f"{out}/{name}.pdf"
        if not os.path.exists(path):
            r = requests.get(f"https://arxiv.org/pdf/{aid}", timeout=60)
            print(name, "status:", r.status_code)
            if r.status_code == 200:
                open(path, "wb").write(r.content)
            time.sleep(3)  # be polite to arXiv
        if os.path.exists(path):
            rd = PdfReader(path)
            first = (rd.pages[0].extract_text() or "")[:90].replace("\n", " ")
            print(f"{name} | pages: {len(rd.pages)} | {first}")

if __name__ == "__main__":
    main()
