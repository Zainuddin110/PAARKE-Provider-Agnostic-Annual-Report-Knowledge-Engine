"""Tests for FastAPI web endpoints and HTML UI delivery."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.base import LLMResult
from app.web.server import create_app
from tests.conftest import create_sample_annual_report_pdf


def test_web_upload_list_inspect_and_query_flow(tmp_path: Path) -> None:
    settings = Settings(
        llm_provider="openai",
        openai_api_key="sk-test",
        openai_model="gpt-4o-mini",
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        anthropic_api_key=None,
        anthropic_model="claude-sonnet-4-20250514",
        max_chunk_chars=2400,
        chunk_overlap_chars=250,
        top_k_chunks=6,
        llm_temperature=0.0,
        llm_max_tokens=1024,
        data_dir=tmp_path / "data",
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings)
    client = TestClient(app)

    # 1. HTML homepage loads cleanly
    home = client.get("/")
    assert home.status_code == 200
    assert "Annual Report Knowledge Engine" in home.text

    # 2. Health endpoint reflects PyMuPDF local extraction
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["active_provider"] == "openai"

    # 3. Upload PDF
    pdf_path = create_sample_annual_report_pdf(tmp_path / "sample.pdf")
    with pdf_path.open("rb") as fh:
        up = client.post("/api/documents/upload", files={"file": ("sample.pdf", fh, "application/pdf")})
    assert up.status_code == 200
    doc = up.json()["document"]
    assert doc["total_pages"] == 4
    assert doc["total_tables"] == 3

    # 4. Inspect extracted table chunks
    chunks_res = client.get(f"/api/documents/{doc['doc_id']}/chunks?tables_only=true")
    assert chunks_res.status_code == 200
    assert chunks_res.json()["total_matching"] == 3

    # 5. Query endpoint using mocked provider
    mock_result = LLMResult(
        text='{"found": true, "answer": "Total Assets as at March 31, 2024 were INR 4,588.70 Crores.", '
        '"citations": [{"chunk_id": "x", "page_number": 2, "section": "Consolidated Balance Sheet", '
        '"excerpt": "| Total Assets | | 4,588.70 | 3,807.80 |"}]}',
        provider="openai",
        model="gpt-4o-mini",
    )
    with patch("app.llm.openai_provider.OpenAIProvider.generate", return_value=mock_result):
        q_res = client.post(
            "/api/query",
            json={"doc_id": doc["doc_id"], "question": "What were Total Assets on March 31, 2024?"},
        )
    assert q_res.status_code == 200
    body = q_res.json()
    assert body["found"] is True
    assert "4,588.70" in body["answer"]
    assert body["citations"][0]["page_number"] == 2

    # 6. Async upload + job progress endpoint
    import time
    with pdf_path.open("rb") as fh:
        async_up = client.post("/api/documents/upload-async", files={"file": ("sample.pdf", fh, "application/pdf")})
    assert async_up.status_code == 200
    job_id = async_up.json()["job_id"]
    job_data = None
    for _ in range(30):
        jr = client.get(f"/api/jobs/{job_id}")
        assert jr.status_code == 200
        job_data = jr.json()
        if job_data["status"] == "done":
            break
        time.sleep(0.1)
    assert job_data is not None and job_data["status"] == "done"
    assert job_data["percent"] == 100
    assert job_data["document"]["total_pages"] == 4
