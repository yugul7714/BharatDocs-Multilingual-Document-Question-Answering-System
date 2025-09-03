DOC_JSONL_NOTE = """
Each line is a page or chunk record.
"""

# Page-level after OCR
# {
#   "doc_id": "pg_manual_2025",
#   "page_no": 12,
#   "image_path": "data/processed/pg_manual_2025/page_012.png",
#   "tokens": [{"text": "Grade", "bbox": [x1,y1,x2,y2], "conf": 0.97}, ...],
#   "full_text": "...page text...",
#   "language": "en"  # or "hi", "code-mixed"
# }

# Chunk-level for retrieval
# {
#   "doc_id": "pg_manual_2025",
#   "chunk_id": "pg_manual_2025_p12_c03",
#   "page_no": 12,
#   "text": "A student securing less than C grade shall be deemed to have failed...",
#   "spans": [{"start": 2, "end": 18, "bbox": [..]}],
#   "embedding": [..]  # optional, stored separately in FAISS
# }

# NER labels (BIO) for invoices/forms
# {
#   "doc_id": "invoice_001",
#   "page_no": 1,
#   "tokens": [{"text": "Total", "bbox": [...], "label": "B-TOTAL"}, ...]
# }

# QA dataset (for RAG eval)
# {
#   "qid": "pgm_q1",
#   "question": "What grade is considered fail?",
#   "answers": ["below C", "less than C"],
#   "doc_id": "pg_manual_2025",
#   "gold_citation": {"page_no": 22, "snippet": "less than C grade shall..."}
# }