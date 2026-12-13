"""BM25, dense, hybrid (reciprocal rank fusion) retrieval + optional cross-encoder reranker."""
import re
import numpy as np
from rank_bm25 import BM25Okapi

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
tok = lambda s: re.findall(r"\w+", s.lower())

def rrf(rankings, k=60):
    """Reciprocal Rank Fusion over several ranked lists of chunk indices."""
    scores = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores, key=scores.get, reverse=True)

class Retriever:
    def __init__(self, chunks, mode="hybrid", rerank=False):
        assert mode in ("bm25", "dense", "hybrid")
        self.chunks, self.mode, self.use_rerank = chunks, mode, rerank
        if mode in ("bm25", "hybrid"):
            self.bm25 = BM25Okapi([tok(c["text"]) for c in chunks])
        if mode in ("dense", "hybrid"):
            from sentence_transformers import SentenceTransformer
            self.enc = SentenceTransformer(DENSE_MODEL)
            self.emb = self.enc.encode([c["text"] for c in chunks], normalize_embeddings=True,
                                       batch_size=64, show_progress_bar=True)
        if rerank:
            from sentence_transformers import CrossEncoder
            self.ce = CrossEncoder(RERANK_MODEL)

    def _bm25_rank(self, q, n):
        return list(np.argsort(-self.bm25.get_scores(tok(q)))[:n])

    def _dense_rank(self, q, n):
        qe = self.enc.encode([q], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.emb @ qe))[:n])

    def search(self, query, k=5, pool=30):
        n = pool if self.use_rerank else max(k, 1)
        if self.mode == "bm25":
            ranked = self._bm25_rank(query, n)
        elif self.mode == "dense":
            ranked = self._dense_rank(query, n)
        else:
            ranked = rrf([self._bm25_rank(query, pool), self._dense_rank(query, pool)])[:n]
        if self.use_rerank:
            sc = self.ce.predict([(query, self.chunks[i]["text"]) for i in ranked])
            ranked = [ranked[j] for j in np.argsort(-sc)]
        return [self.chunks[int(i)] for i in ranked[:k]]
