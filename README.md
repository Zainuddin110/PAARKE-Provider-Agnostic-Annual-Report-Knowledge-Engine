# PAARKE: Provider-Agnostic Annual Report Knowledge Engine

I built an audit-grade Q&A web application for extracting and querying financial statements, notes, and governance disclosures from 100+ page corporate Annual Report PDFs. All PDF parsing runs locally using PyMuPDF (`fitz`), so raw PDF files are never uploaded to external LLM file APIs.

To preserve financial table and layout integrity, the extractor combines PyMuPDF's `find_tables()` with custom header-row recovery for unbordered year columns sitting above ruled tables, a coordinate-based grid fallback for borderless tables, and column-first ordering for two-column layouts. A table-preserving chunker keeps financial tables whole with page and section metadata, and a local BM25 + TF-IDF hybrid retriever (with financial synonym expansion and multi-hop entity bridging) sends only relevant text and Markdown tables to a unified LLM adapter supporting OpenAI, Google Gemini, and Anthropic via `.env`.

Every response enforces verbatim citations with source page numbers and section headers, returning `"Information not found in the provided document"` when evidence is absent. The application includes both a FastAPI HTML/CSS interface (`python run.py`) and a Streamlit interface (`streamlit run streamlit_app.py`), backed by a pytest suite (`pytest -v`). To run it locally, install `requirements.txt`, copy `.env.example` to `.env` with your `LLM_PROVIDER` and API key, and launch either UI.

The same project I have deployed on streamlit as well. https://paarke.streamlit.app/
