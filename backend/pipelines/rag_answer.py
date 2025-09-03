from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import textwrap

# use_fast=False avoids the tiktoken/fast conversion path
tok = AutoTokenizer.from_pretrained("google/mt5-small", use_fast=False)
gen = AutoModelForSeq2SeqLM.from_pretrained("google/mt5-small")

def build_prompt(question:str, contexts:list):
    ctx = "\n\n".join([f"[p.{c['page_no']}] {c['text']}" for c in contexts])
    return f"Answer the question using ONLY the context. If not present, say 'Not found'.\n\nContext:\n{ctx}\n\nQ: {question}\nA:"

def answer(question, contexts, max_new_tokens=64):
    prompt = build_prompt(question, contexts)
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
    ids = gen.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=4)
    ans = tok.decode(ids[0], skip_special_tokens=True).strip()
    # naive citation: take the highest-scoring context as source
    cite = {"page_no": contexts[0]["page_no"], "snippet": textwrap.shorten(contexts[0]["text"], width=140)}
    return ans, cite