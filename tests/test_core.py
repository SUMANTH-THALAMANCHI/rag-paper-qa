import sys; sys.path.insert(0, "src")
from chunking import chunk_words, clean
from metrics import recall_at_k, reciprocal_rank, keyword_score, faithfulness, abstained

def test_chunking_overlap():
    words = [str(i) for i in range(10)]
    cs = list(chunk_words(words, 4, 1))
    assert cs[0] == "0 1 2 3" and cs[1] == "3 4 5 6" and cs[-1].endswith("9")

def test_clean():
    assert clean("exam-\nple  text\n here") == "example text here"

def test_retrieval_metrics():
    ch = [{"paper": "rag", "page": 1, "text": "foo"},
          {"paper": "lora", "page": 2, "text": "LoRA freezes the pre-trained model weights."}]
    assert recall_at_k(ch, "lora", "freezes the pre-trained model weights", 1) == 0.0
    assert recall_at_k(ch, "lora", "freezes the pre-trained model weights", 2) == 1.0
    assert reciprocal_rank(ch, "lora", "freezes the pre-trained model weights") == 0.5

def test_answer_metrics():
    assert keyword_score("It freezes weights using low-rank matrices", ["freezes", "low-rank", "adapter"]) == 2 / 3
    assert abstained("Not enough information in the provided papers.")

def test_faithfulness():
    ps = [{"paper": "lora", "page": 1, "text": "LoRA freezes pretrained weights and injects trainable low-rank matrices"}]
    s, t = faithfulness("LoRA freezes pretrained weights and injects low-rank matrices [1]. It cures cancer entirely [1].", ps)
    assert (s, t) == (1, 2)
    assert faithfulness("Uncited claim about weights.", ps) == (0, 1)
