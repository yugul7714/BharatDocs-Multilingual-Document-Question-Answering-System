# BharatDocs — Multilingual Document QA System

BharatDocs is a full-stack project that enables **question answering over PDF documents** using OCR (Optical Character Recognition), Information Retrieval, and Natural Language Understanding.  
It supports **multilingual text extraction** (English + Indian languages) and uses a hybrid retriever (sparse + dense) combined with a sequence-to-sequence QA model for accurate, explainable results.

---

## 🚀 Features
- **PDF Ingestion**: Convert PDF pages into images and run OCR with [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR).
- **Text Chunking**: Breaks long OCR text into overlapping chunks for efficient retrieval and QA.
- **Hybrid Retrieval**: 
  - Sparse retrieval via **BM25**.
  - Dense retrieval via **FAISS** using `sentence-transformers/all-MiniLM-L6-v2` embeddings (384-d).
- **Question Answering**: Uses `google/mt5-small` (multilingual T5) for abstractive answers.
- **Faithfulness Checking**: Uses `joeddav/xlm-roberta-large-xnli` to verify if the generated answer is supported by retrieved evidence.
- **UI**: Simple [Streamlit](https://streamlit.io/) frontend for uploading PDFs and asking questions.
- **Backend**: [FastAPI](https://fastapi.tiangolo.com/) REST API with CORS support.

---

## 🛠️ Tech Stack
Python, FastAPI, Streamlit, Tesseract OCR, PaddleOCR, HuggingFace Transformers, FAISS, BM25, Sentence-Transformers, PyMuPDF, Uvicorn

---

## 📂 Project Structure
```
bharatdocs/
│── backend/
│   ├── app.py                 # FastAPI backend
│   ├── pipelines/
│   │   ├── ingest_pdf.py      # PDF → images
│   │   ├── ocr.py             # OCR pipelines
│   │   ├── chunk.py           # Text chunking
│   │   ├── rag_answer.py      # RAG QA pipeline
│   │   └── faithfulness.py    # Faithfulness check
│   ├── retriever/
│   │   ├── faiss_store.py     # Dense retrieval
│   │   └── bm25.py            # Sparse retrieval
│── frontend/
│   └── app.py                 # Streamlit UI
│── data/                      # Raw & processed docs
│── requirements.txt
│── README.md
│── Makefile
```

---

## ⚙️ Installation

### 1. Clone repo & create virtual environment
```bash
git clone https://github.com/yourusername/bharatdocs.git
cd bharatdocs

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⚠️ System dependencies:  
- Install **Tesseract OCR**  
  ```bash
  brew install tesseract      # Mac
  sudo apt-get install tesseract-ocr -y   # Linux
  ```
- Install **poppler-utils** (for PDF to image conversion)  
  ```bash
  brew install poppler        # Mac
  sudo apt-get install poppler-utils -y   # Linux
  ```

---

## ▶️ Running the Project

### Start the API
```bash
make run-api
```
This runs FastAPI at [http://127.0.0.1:8000](http://127.0.0.1:8000).

### Start the UI
```bash
make run-ui
```
This launches Streamlit at [http://localhost:8501](http://localhost:8501).

---

## 📖 Usage

1. Open the **Streamlit UI**.
2. Upload a PDF document.
3. Click **Ingest** → backend extracts text, chunks it, and builds indices.
4. Ask questions in natural language.
5. Get answers with **citations** and **faithfulness checks**.

---

## 📊 Example

- Upload: `PG-Manual.pdf`
- Ask: *"Summarize page 1 in English."*
- Output:
  ```json
  {
    "answer": "This page describes the postgraduate manual guidelines...",
    "citation": "page_001.png",
    "supported": true
  }
  ```

---

## 📝 Resume-Ready Highlights
- Built a **multilingual Document QA system** using **OCR + Retrieval + Generative QA**.  
- Designed **hybrid retriever** with BM25 (sparse) + FAISS (dense embeddings via MiniLM, 384-d).  
- Implemented QA with **google/mt5-small** and faithfulness validation with **XLM-RoBERTa-large XNLI**.  
- Developed **FastAPI backend** and **Streamlit UI** for end-to-end document ingestion and QA.  
- Achieved **<3s ingestion for single-page PDFs** and **multilingual support (English + Indian languages)**.

---

## 📌 Future Work
- Fine-tuning MT5 on domain-specific corpora.
- Support for **batch multi-document ingestion**.
- Enhanced UI with answer highlighting inside PDF.
- Docker containerization for deployment.

---

