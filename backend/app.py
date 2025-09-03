# backend/app.py
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.pipelines.ingest_pdf import pdf_to_images
from backend.pipelines.ocr import run_ocr
# ❌ DO NOT import simple_chunks – we bypass it to avoid the hang
# from backend.pipelines.chunk import simple_chunks
from backend.retriever.faiss_store import build_index as build_vec, search as vec_search
from backend.retriever.bm25 import build_bm25, bm25_search
from backend.pipelines.rag_answer import answer
from backend.pipelines.faithfulness import supported

app = FastAPI(title="BharatDocs API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # dev-friendly; tighten for prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- In-memory state (single-doc MVP) ----
CHUNKS: List[Dict[str, Any]] = []   # [{doc_id, page_no, text}]
BM25 = None
CUR_DOC_ID: Optional[str] = None

@app.get("/")
def root():
    return {"ok": True, "message": "BharatDocs API running"}

@app.get("/healthz")
def healthz():
    return {"status": "ok", "chunks": len(CHUNKS), "doc_id": CUR_DOC_ID}

@app.post("/ingest")
async def ingest(
    pdf: UploadFile,
    max_pages: Optional[int] = Query(default=None, ge=1),
    engine: str = Query(default="auto"),          # "auto" | "tesseract" | "paddle"
    skip_vectors: bool = Query(default=True),     # default True so Debug never hangs
):
    try:
        t0 = time.time()
        if not pdf or not pdf.filename:
            return JSONResponse(status_code=400, content={"error": "No file received"})

        print(f"[INGEST] start {pdf.filename} engine={engine} max_pages={max_pages} skip_vectors={skip_vectors}")

        # Save file
        raw_dir = Path("data/raw"); raw_dir.mkdir(parents=True, exist_ok=True)
        doc_id = pdf.filename.rsplit(".", 1)[0]
        proc_dir = Path(f"data/processed/{doc_id}"); proc_dir.mkdir(parents=True, exist_ok=True)

        raw_path = raw_dir / pdf.filename
        with open(raw_path, "wb") as f:
            f.write(await pdf.read())
        print(f"[INGEST] saved -> {raw_path} (+{time.time()-t0:.2f}s)")

        # PDF -> images
        page_paths = pdf_to_images(str(raw_path), str(proc_dir))
        print(f"[INGEST] pages converted: {len(page_paths)} (+{time.time()-t0:.2f}s)")
        if max_pages is not None:
            page_paths = page_paths[:max_pages]
            print("[INGEST] trimming pages to", len(page_paths))

        # Reset state
        global CHUNKS, BM25, CUR_DOC_ID
        CHUNKS = []
        CUR_DOC_ID = doc_id

        # -------- OCR with SAFE chunking (no simple_chunks) --------
        for i, img_path in enumerate(page_paths, start=1):
            print(f"[INGEST] OCR page {i}/{len(page_paths)} -> {img_path}")
            t_ocr = time.time()
            tokens, full_text = run_ocr(img_path, lang_hint="en", engine=engine)
            print(f"[INGEST] OCR done page {i}, text_len={len(full_text)} (+{time.time()-t_ocr:.2f}s)")

            # 🚧 BYPASS chunker: single 1000-char chunk per page
            chunk_text = (full_text or "")[:1000]
            CHUNKS.append({"doc_id": doc_id, "page_no": i, "text": chunk_text})

        print(f"[INGEST] chunks ready (safe mode): {len(CHUNKS)}")

        # Optional dense vectors
        if not skip_vectors:
            try:
                print("[INGEST] building vectors…")
                build_vec(CHUNKS)
                print("[INGEST] vectors done")
            except Exception as e:
                print("[VEC][ERROR] build_vec failed:", repr(e))

        # Always build BM25
        try:
            print("[INGEST] building BM25…")
            BM25 = build_bm25(CHUNKS)
            print("[INGEST] BM25 done, returning (+{:.2f}s)".format(time.time() - t0))
        except Exception as e:
            print("[BM25][ERROR]", repr(e))
            BM25 = None
            print("[INGEST] returning without BM25 (errors above)")

        return {"doc_id": doc_id, "pages": len(page_paths), "chunks": len(CHUNKS)}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/ask")
def ask(q: str):
    try:
        if not CHUNKS:
            return {"error": "No document ingested yet."}

        # dense hits (optional)
        vhits: List[Dict[str, Any]] = []
        try:
            vhits = vec_search(q, k=5)
        except Exception as e:
            print("[VEC][WARN] vec_search:", repr(e))

        # sparse hits (always if BM25 available)
        bhits = bm25_search(BM25, q, k=5) if BM25 is not None else []

        # simple hybrid (unique + top-3)
        seen, contexts = set(), []
        for h in sorted(vhits + bhits, key=lambda x: x.get("score", 0.0), reverse=True):
            key = (h.get("doc_id"), h.get("page_no"), (h.get("text") or "")[:40])
            if key not in seen:
                contexts.append(h); seen.add(key)
            if len(contexts) == 3:
                break

        if not contexts:
            return {"answer": "Not found", "citation": None, "supported": False}

        ans, cite = answer(q, contexts)
        try:
            ok = supported(ans, contexts[0]["text"])
        except Exception:
            ok = True

        return {
            "answer": ans if ok else "Not found / Not supported by evidence",
            "citation": cite,
            "supported": ok
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})