# Research Paper Q&A with Evaluation (RAG)

Ask questions about 10 arXiv papers (LoRA, QLoRA, RAG, DPR, ...) and get an answer with
citations (paper, page). The focus of the project is **measuring** the system, not just
building it: retrieval quality, answer correctness, hallucination, and ablations.

> **Status: pipeline code complete. Evaluation in progress.** Retrieval, generation, metrics and
> ablation code are implemented and unit-tested (chunking + metrics). The hand-written eval set and
> the measured results will be added here; no numbers are reported until they are actually measured.

## Pipeline

| Stage | Implementation |
|---|---|
| Ingest | `pypdf`, page-aware word chunks (chunks never cross pages, so page citations are exact) |
| Retrieval | BM25 (`rank_bm25`), dense (`BAAI/bge-small-en-v1.5`), hybrid via Reciprocal Rank Fusion, optional cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) |
| Generation | `google/gemma-2-2b-it`, prompted to cite passages as `[n]` and to abstain when context lacks the answer |
| Evaluation | `src/metrics.py`, `src/evaluate.py`, `eval/questions.json` |
| Ablations | `src/ablate.py`: chunk size x retrieval mode x reranker |

## Evaluation design

- **Questions**: hand-written (target 40-50) in `eval/questions.json`, each with the gold paper,
  a short `evidence` phrase from the paper, and `answer_keywords`. Some are *unanswerable*
  (the model should abstain).
- **Retrieval**: Recall@k and MRR. A chunk counts as a hit if it is from the gold paper and contains the evidence phrase.
- **Answer correctness**: fraction of gold keywords in the answer (a simple, transparent metric; not an LLM judge).
- **Hallucination proxy**: a sentence is *supported* if it cites a valid passage and >=50% of its content words appear in the cited passages. This is a cheap lexical proxy, not a true factuality check.
- **Abstain accuracy**: on unanswerable questions, does the model say there isn't enough information?

## Results

TBD (will be filled from `results/ablation.csv` and `results/answers.json`).

## Run it (Kaggle / Colab, GPU recommended)

```bash
pip install -r requirements.txt
python src/download.py            # fetch PDFs listed in papers.json
python src/ingest.py --size 200   # build chunks
python src/evaluate.py --mode hybrid --rerank             # retrieval metrics
python src/evaluate.py --mode hybrid --rerank --generate  # + Gemma (needs HF token, accepted Gemma license)
python src/ablate.py              # full retrieval ablation
streamlit run app.py              # demo
python -m pytest tests            # unit tests for chunking + metrics
```

PDFs are not committed (size/copyright). `papers.json` lists the arXiv IDs.

## Limitations (to be extended after experiments)

- Small corpus (10 papers) and small hand-made eval set: differences between configs may be noise.
- Keyword-based correctness and lexical faithfulness are proxies and can miss paraphrases.
- Gemma-2-2B is small; failures may come from the generator, not retrieval.
