"""All evaluation metrics. Pure python so they can be unit-tested without a GPU."""
import re

def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))

def is_hit(chunk, gold_paper, evidence):
    """A retrieved chunk is relevant if it is from the gold paper AND contains the evidence phrase."""
    return chunk["paper"] == gold_paper and norm(evidence) in norm(chunk["text"])

def recall_at_k(retrieved, gold_paper, evidence, k):
    return float(any(is_hit(c, gold_paper, evidence) for c in retrieved[:k]))

def reciprocal_rank(retrieved, gold_paper, evidence):
    for r, c in enumerate(retrieved, 1):
        if is_hit(c, gold_paper, evidence):
            return 1.0 / r
    return 0.0

def keyword_score(answer, keywords):
    """Fraction of gold keywords present in the answer."""
    a = norm(answer)
    return sum(norm(k) in a for k in keywords) / max(len(keywords), 1)

def abstained(answer):
    return "not enough information" in answer.lower()

_STOP = set("the a an of to in and or for with that this is are was were be by on as it its from at which "
            "their using used use can has have been not also than then these those such".split())

def _content_words(s):
    return {w for w in norm(s).split() if len(w) > 3 and w not in _STOP}

def faithfulness(answer, passages):
    """Cheap hallucination proxy. A sentence is 'supported' if it cites a valid passage [n] and
    >=50% of its content words appear in the cited passages. Returns (supported, total)."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    sup = 0
    for s in sents:
        cites = [int(x) for x in re.findall(r"\[(\d+)\]", s)]
        cites = [c for c in cites if 1 <= c <= len(passages)]
        if not cites:
            continue
        words = _content_words(re.sub(r"\[\d+\]", "", s))
        if not words:
            continue
        ctx = _content_words(" ".join(passages[c - 1]["text"] for c in cites))
        if len(words & ctx) / len(words) >= 0.5:
            sup += 1
    return sup, len(sents)
