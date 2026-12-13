"""Answer generation with Gemma-2-2B-it. Needs: accepted Gemma license + HF token (HF_TOKEN env var)."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "google/gemma-2-2b-it"
ABSTAIN = "not enough information"

PROMPT = """Answer the question using ONLY the numbered context passages below.
Cite the passages you used like [1] or [2] after each claim.
If the passages do not contain the answer, reply exactly: "Not enough information in the provided papers."

Context:
{context}

Question: {question}
Answer:"""

class Generator:
    def __init__(self, model_name=MODEL):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto")

    def answer(self, question, passages, max_new_tokens=256):
        context = "\n\n".join(f"[{i+1}] ({p['paper']}, p.{p['page']}) {p['text']}"
                              for i, p in enumerate(passages))
        msgs = [{"role": "user", "content": PROMPT.format(context=context, question=question)}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
