from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Public multilingual NLI (works for English + Hindi, no auth needed)
MODEL_ID = "joeddav/xlm-roberta-large-xnli"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
nli = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

def supported(answer: str, evidence: str, thresh: float = 0.5) -> bool:
    """
    Return True if 'answer' is entailed by 'evidence' with prob >= thresh.
    XNLI label order: [contradiction, neutral, entailment]
    """
    inputs = tok([evidence], [answer], return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = nli(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    entail = probs[2].item()
    return entail >= thresh