from rank_bm25 import BM25Okapi
import re

_tokenized = None
_corpus = None

def _tok(t): return re.findall(r"\w+", t.lower())

def build_bm25(chunks):
    global _tokenized, _corpus
    _corpus = chunks
    _tokenized = [ _tok(c["text"]) for c in chunks ]
    return BM25Okapi(_tokenized)

def bm25_search(bm25, query, k=5):
    toks = _tok(query)
    scores = bm25.get_scores(toks)
    idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [{**_corpus[i], "bm25": float(scores[i])} for i in idxs]