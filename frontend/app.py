# frontend/app.py
import streamlit as st
import requests

BACKEND = "http://localhost:8000"
st.set_page_config(page_title="BharatDocs", page_icon="📄", layout="centered")
st.title("📄 BharatDocs — Document QA")

# ---- Sidebar Mode ----
mode = st.sidebar.selectbox("Mode", ["Production", "Debug"], index=1)
if mode == "Debug":
    st.sidebar.caption("Fast ingest for testing (subset of pages, Tesseract).")
    max_pages = st.sidebar.number_input("Max pages", min_value=1, max_value=20, value=3, step=1)
    engine = "tesseract"
    timeout_ingest = 1800  # 30 min just in case
else:
    st.sidebar.caption("Full OCR + multilingual (Paddle if available).")
    max_pages = None
    engine = "auto"
    timeout_ingest = 3600  # large PDFs can take a while first time

# ---- Upload & Ingest ----
st.subheader("1) Upload your PDF")
pdf = st.file_uploader("Choose a PDF", type=["pdf"])

if "doc_info" not in st.session_state:
    st.session_state.doc_info = None

if pdf and st.button("Ingest"):
    with st.spinner("Uploading & processing…"):
        files = {"pdf": (pdf.name, pdf.getvalue(), "application/pdf")}
        params = {"engine": engine}
        if max_pages is not None:
            params["max_pages"] = int(max_pages)
        try:
            r = requests.post(f"{BACKEND}/ingest", params=params, files=files, timeout=timeout_ingest)
            ctype = r.headers.get("content-type", "")
            if r.ok and "application/json" in ctype:
                data = r.json()
                st.session_state.doc_info = data
                st.success(
                    f"Ingested ✅  doc_id: {data.get('doc_id')} "
                    f"• Pages: {data.get('pages')} • Chunks: {data.get('chunks')}"
                )
            else:
                st.error(f"Backend error {r.status_code}. Body (first 2KB):\n\n{r.text[:2000]}")
        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")

# ---- Ask a Question ----
st.subheader("2) Ask a question about this document")
q = st.text_input("Your question", placeholder="On what grade is a student considered fail?")
if st.button("Ask") and q:
    with st.spinner("Thinking…"):
        try:
            r = requests.get(f"{BACKEND}/ask", params={"q": q}, timeout=180)
            ctype = r.headers.get("content-type", "")
            if r.ok and "application/json" in ctype:
                data = r.json()
                st.markdown(f"**Answer:** {data.get('answer')}")
                cite = data.get("citation", {})
                supported = data.get("supported", False)
                if cite:
                    st.caption(f"Source: page {cite.get('page_no')} • “{cite.get('snippet','')}”")
                st.markdown(f"**Faithfulness:** {'✅ supported' if supported else '⚠️ not supported'}")
            else:
                st.error(f"Backend error {r.status_code}. Body (first 2KB):\n\n{r.text[:2000]}")
        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")

st.markdown("---")
st.caption("Keep the backend running: `make run-api`. Switch modes in the left sidebar.")