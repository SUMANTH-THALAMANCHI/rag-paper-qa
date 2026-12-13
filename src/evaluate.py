"""Run retrieval (+ optional generation) over eval/questions.json and print/save metrics."""
import argparse, json
import numpy as np
from metrics import recall_at_k, reciprocal_rank, keyword_score, abstained, faithfulness

def eval_retrieval(retriever, questions, k=5):
    rec, mrr = [], []
    for q in questions:
        if not q.get("answerable", True):
            continue
        got = retriever.search(q["question"], k=max(k, 10))
        rec.append(recall_at_k(got, q["gold_paper"], q["evidence"], k))
        mrr.append(reciprocal_rank(got, q["gold_paper"], q["evidence"]))
    return {f"recall@{k}": float(np.mean(rec)), "mrr": float(np.mean(mrr)), "n": len(rec)}

def eval_generation(retriever, generator, questions, k=5):
    rows, corr, faith_s, faith_t, abst_ok, n_unans = [], [], 0, 0, 0, 0
    for q in questions:
        passages = retriever.search(q["question"], k=k)
        ans = generator.answer(q["question"], passages)
        if q.get("answerable", True):
            corr.append(keyword_score(ans, q["answer_keywords"]))
            s, t = faithfulness(ans, passages)
            faith_s += s; faith_t += t
        else:
            n_unans += 1; abst_ok += int(abstained(ans))
        rows.append({"question": q["question"], "answer": ans,
                     "passages": [(p["paper"], p["page"]) for p in passages]})
    return {"answer_correctness": float(np.mean(corr)) if corr else None,
            "supported_sentence_rate": faith_s / max(faith_t, 1),
            "hallucination_proxy": 1 - faith_s / max(faith_t, 1),
            "abstain_accuracy": abst_ok / n_unans if n_unans else None}, rows

if __name__ == "__main__":
    from ingest import load_or_build
    from retrieval import Retriever
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--generate", action="store_true", help="also run Gemma (needs GPU + HF token)")
    a = ap.parse_args()
    qs = json.load(open("eval/questions.json"))
    r = Retriever(load_or_build(a.chunk_size), a.mode, a.rerank)
    res = eval_retrieval(r, qs, a.k)
    if a.generate:
        from generate import Generator
        g, rows = eval_generation(r, Generator(), qs, a.k)
        res.update(g)
        json.dump(rows, open("results/answers.json", "w"), indent=1)
    print(json.dumps(res, indent=2))
