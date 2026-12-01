# PAARKE — Provider-Agnostic Annual Report Knowledge Engine

An audit-focused Q&A web application for extracting and querying financial statements, tables, and governance disclosures from 100+ page corporate Annual Report PDFs. Built with Python, PyMuPDF (`fitz`), FastAPI, and Streamlit, using official OpenAI, Google Gemini, and Anthropic SDKs behind a unified provider interface.

---

## Why I Built It This Way

Corporate annual reports break standard RAG pipelines in three predictable places:

1. **Scrambled financial tables:** Plain text dumps turn multi-column Balance Sheets and Income Statements into flat lists of numbers that lose their year-over-year alignment. Even PyMuPDF's built-in `find_tables()` sometimes misses the unbordered year header row sitting right above a ruled table (for example, `2025 | 2024 | 2023` sitting above `NET SALES` in Procter & Gamble's 2025 10-K), or skips borderless tables aligned purely by whitespace.
2. **Multi-column narrative layouts:** Sections like the Board of Directors often use two-column card grids. A naive top-to-bottom sort interleaves adjacent columns—pairing Director A's name with Director B's biography.
3. **Provider lock-in via embeddings:** Many "provider-agnostic" apps still rely on OpenAI embeddings under the hood, which breaks if you only have an Anthropic or Gemini key configured.

### Key Engineering Decisions

- **Strict local PDF parsing (`PyMuPDF` only):** Raw PDFs are never uploaded to LLM file APIs. Every page, heading, and table is extracted locally via `app/extraction/pdf_extractor.py` and converted to structured text and Markdown tables.
- **Dual-strategy table extraction + header recovery:**
  - Uses `page.find_tables(strategy="lines")` on pages containing vector rules/drawings, and inspects the band immediately above the table top edge (`_recover_header_row_above`) to re-attach unbordered year/unit headers when row 0 already contains numeric figures.
  - Falls back to a coordinate-based column-gap clustering detector (`_extract_layout_tables`) for borderless financial tables.
  - Detects two-column text regions (`_order_blocks_reading_order`) and reads left-column blocks before right-column blocks so headings stay attached to their own paragraphs.
- **Table-atomic chunking:** `TablePreservingChunker` (`app/extraction/chunker.py`) never splits a financial table across arbitrary token boundaries. Each chunk carries its section header, section path, page numbers, and table title. (If an unusually large table exceeds `MAX_TABLE_CHARS`, it splits only on complete rows and repeats the Markdown column headers.)
- **Zero-API-key hybrid retrieval:** `HybridFinancialRetriever` (`app/retrieval/retriever.py`) combines BM25, sparse TF-IDF cosine similarity, Reciprocal Rank Fusion, financial synonym expansion (e.g., `revenue` <-> `sales`, `cfo` <-> `chief financial officer`), and page/note/table metadata boosts. No external vector DB or embedding key is needed.
- **Multi-hop entity bridging:** Compound questions (such as identifying a company's largest customer in the financial notes and then finding which Board Director was that customer's CFO) trigger query decomposition and a second retrieval pass using entities discovered in Hop 1 (`app/engine/qa_engine.py`). Simple single-hop questions still finish in one LLM call.
- **Provider abstraction & citation audit:** `LLMProvider` (`app/llm/base.py`) decouples the Q&A engine from vendor SDKs (`openai`, `google-genai`, `anthropic`). Every answer is verified against retrieved chunks (`verified_in_source`), and missing/ambiguous queries return `Information not found in the provided document`.

---

## Project Structure

```text
.
├── app/
│   ├── config.py                  # Loads provider, keys, and tuning flags strictly from .env
│   ├── models.py                  # Pydantic data models (tables, blocks, chunks, citations)
│   ├── extraction/
│   │   ├── pdf_extractor.py       # PyMuPDF extraction, header recovery, 2-column & table parsing
│   │   └── chunker.py             # Table-preserving, metadata-aware chunker
│   ├── retrieval/
│   │   ├── retriever.py           # Local BM25 + TF-IDF + RRF + financial synonym boosting
│   │   └── store.py               # Local JSON document/chunk store (per-PDF SHA-256 index)
│   ├── llm/
│   │   ├── base.py                # Abstract LLMProvider interface
│   │   ├── openai_provider.py     # Official openai SDK adapter
│   │   ├── gemini_provider.py     # Official google-genai SDK adapter (with 503/504 fallback)
│   │   ├── anthropic_provider.py  # Official anthropic SDK adapter
│   │   └── factory.py             # Instantiates active provider from .env / override
│   ├── engine/
│   │   ├── prompt.py              # Audit grounding, query decomposition & bridging prompts
│   │   └── qa_engine.py           # Ingestion, multi-hop retrieval, and citation verification
│   └── web/
│       ├── server.py              # FastAPI backend & REST endpoints
│       ├── templates/index.html   # HTML5 UI
│       └── static/                # CSS & vanilla JS (Markdown table rendering + audit trail)
├── tests/                         # Pytest suite (extraction, chunking, providers, QA, FastAPI)
├── streamlit_app.py               # Alternative Streamlit UI sharing the same engine
├── run.py                         # FastAPI/Uvicorn entry point
├── requirements.txt
└── .env.example
```

---

## Setup & Running Locally

**Prerequisites:** Python 3.10+

1. **Clone and create a virtual environment:**
   ```bash
   git clone https://github.com/Zainuddin110/PAARKE-Provider-Agnostic-Annual-Report-Knowledge-Engine.git
   cd PAARKE-Provider-Agnostic-Annual-Report-Knowledge-Engine
   python -m venv .venv
   ```
   Activate it:
   - Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure `.env`:**
   ```bash
   cp .env.example .env
   ```
   Set `LLM_PROVIDER` (`openai`, `gemini`, or `anthropic`) and add the matching API key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY`).

4. **Start the application (choose either interface):**
   - **FastAPI + HTML/CSS UI:**
     ```bash
     python run.py
     ```
     Open `http://127.0.0.1:8000`.
   - **Streamlit UI:**
     ```bash
     streamlit run streamlit_app.py
     ```
     Open `http://127.0.0.1:8501`.

---

## Running Tests

The test suite generates multi-page synthetic Annual Reports (including bordered tables, pure whitespace tables, two-column layouts, and a 104-page stress test) and mocks the official LLM SDKs:

```bash
pytest -v
```

---

## Known Limitations

- **Scanned / image-only PDFs:** Extraction relies strictly on PyMuPDF text and vector layout without OCR, so image-only PDFs without an embedded text layer are not supported.
- **Single-node local index:** Extracted chunks are stored on local disk (`DATA_DIR`, default `data/`), so production deployments should run a single worker (`--workers 1`) with persistent storage attached.
