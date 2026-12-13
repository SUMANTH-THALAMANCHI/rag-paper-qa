"""Retrieval ablation: chunk size x {bm25,dense,hybrid} x reranker -> results/ablation.csv"""
import json, itertools
import pandas as pd
from ingest import load_or_build
from retrieval import Retriever
from evaluate import eval_retrieval

qs = json.load(open("eval/questions.json"))
rows = []
for size, mode, rerank in itertools.product([100, 200, 400], ["bm25", "dense", "hybrid"], [False, True]):
    r = Retriever(load_or_build(size, size // 5), mode, rerank)
    res = eval_retrieval(r, qs, k=5)
    rows.append({"chunk_size": size, "mode": mode, "rerank": rerank, **res})
    print(rows[-1])
df = pd.DataFrame(rows)
df.to_csv("results/ablation.csv", index=False)
print(df.sort_values("recall@5", ascending=False).to_string(index=False))
