# backend/retriever/faiss_store.py
import faiss
import numpy as np
from typing import List, Dict

# Use a SMALL, fast multilingual model (≈120MB) instead of heavy ones
# Good choices: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# If you only need English, "all-MiniLM-L6-v2" is even faster.
import faiss, numpy as np
MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_model = None
_index = None
_texts: List[str] = []
_meta: List[Dict] = []

def _get_model():
    global _model
    if _model is None:
        print(f"[VEC] loading model: {MODEL_ID}")
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_ID)
        # warmup
        _ = _model.encode(["warmup"], normalize_embeddings=True)
        print("[VEC] model ready")
    return _model

def _encode(texts: List[str]) -> np.ndarray:
    model = _get_model()
    print(f"[VEC] encoding {len(texts)} chunks …")
    emb = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    print("[VEC] encoding done")
    return emb.astype("float32")

def build_index(chunks: List[Dict]):
    """Builds a new FAISS index from chunks = [{text, ...}, ...]."""
    global _index, _texts, _meta
    _texts = [c["text"] for c in chunks]
    _meta  = [{k: v for k, v in c.items() if k != "text"} for c in chunks]

    if not _texts:
        # empty index
        _index = faiss.IndexFlatIP(384)  # MiniLM dims
        print("[VEC] empty index created")
        return

    X = _encode(_texts)
    dim = X.shape[1]
    _index = faiss.IndexFlatIP(dim)
    print(f"[VEC] adding vectors to FAISS: n={X.shape[0]}, dim={dim}")
    _index.add(X)
    print("[VEC] FAISS index built")

def search(query: str, k: int = 5) -> List[Dict]:
    """Search current FAISS index; returns list of hits with metadata + scores."""
    global _index, _texts, _meta
    if _index is None or _index.ntotal == 0:
        return []

    q = _encode([query])
    scores, idxs = _index.search(q, min(k, _index.ntotal))
    out = []
    for score, i in zip(scores[0].tolist(), idxs[0].tolist()):
        if i == -1:
            continue
        hit = dict(_meta[i])
        hit["text"] = _texts[i]
        hit["score"] = float(score)
        out.append(hit)
    return out