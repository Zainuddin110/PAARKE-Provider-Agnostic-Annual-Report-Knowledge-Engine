"""Tests for end-to-end QA Engine citation verification and missing-info refusal."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.engine.prompt import NOT_FOUND_MESSAGE
from app.engine.qa_engine import AnnualReportQAEngine
from app.llm.base import LLMProvider, LLMRequest, LLMResult
from tests.conftest import create_sample_annual_report_pdf


class StubLLMProvider(LLMProvider):
    """Deterministic stub provider to test retrieval, prompt assembly, and audit verification."""

    def __init__(self, mode: str = "grounded") -> None:
        self.mode = mode
        self.last_request: LLMRequest | None = None

    @property
    def provider_name(self) -> str:
        return "stub-provider"

    @property
    def model_name(self) -> str:
        return "stub-model-v1"

    def generate(self, request: LLMRequest) -> LLMResult:
        self.last_request = request
        if self.mode == "not_found":
            payload = {
                "found": False,
                "answer": NOT_FOUND_MESSAGE,
                "citations": [],
            }
        else:
            payload = {
                "found": True,
                "answer": "Consolidated Revenue from Operations was INR 5,420.60 Crores in FY 2023-24 compared to INR 4,578.20 Crores in FY 2022-23.",
                "citations": [
                    {
                        "chunk_id": "ignored_or_real",
                        "page_number": 3,
                        "section": "Consolidated Statement of Profit and Loss",
                        "excerpt": "| Revenue from Operations | 18 | 5,420.60 | 4,578.20 |",
                    }
                ],
            }
        return LLMResult(text=json.dumps(payload), provider=self.provider_name, model=self.model_name)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="openai",
        openai_api_key="sk-dummy",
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


def test_qa_engine_verifies_verbatim_tabular_citation(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "annual_report.pdf")
    engine = AnnualReportQAEngine(_make_settings(tmp_path))
    meta = engine.ingest_pdf_bytes("annual_report.pdf", pdf_path.read_bytes())

    stub = StubLLMProvider(mode="grounded")
    resp = engine.query(meta.doc_id, "What was the Revenue from Operations in FY 2023-24 vs FY 2022-23?", llm_provider=stub)

    assert resp.found is True
    assert "5,420.60" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].page_number == 3
    assert resp.citations[0].verified_in_source is True
    assert stub.last_request is not None
    assert "5,420.60" in stub.last_request.user_prompt


def test_qa_engine_returns_exact_not_found_message(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "annual_report.pdf")
    engine = AnnualReportQAEngine(_make_settings(tmp_path))
    meta = engine.ingest_pdf_bytes("annual_report.pdf", pdf_path.read_bytes())

    stub = StubLLMProvider(mode="not_found")
    resp = engine.query(meta.doc_id, "What was the CEO bonus in 2019?", llm_provider=stub)

    assert resp.found is False
    assert resp.answer == "Information not found in the provided document"
    assert resp.citations == []


def test_qa_engine_resolves_multihop_bridge_across_pages(tmp_path: Path) -> None:
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    pdf_path = tmp_path / "multihop.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=LETTER)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Customer Concentration Note", styles["Heading1"]),
        Paragraph(
            "Our largest single customer, Walmart Inc., accounted for 16% of consolidated net sales in FY 2025.",
            styles["Normal"],
        ),
        PageBreak(),
        Paragraph("Board of Directors", styles["Heading1"]),
        Paragraph("Brett Biggs", styles["Heading2"]),
        Paragraph("Former Executive Vice President and Chief Financial Officer of Walmart Inc.", styles["Normal"]),
    ]
    doc.build(story)

    engine = AnnualReportQAEngine(_make_settings(tmp_path))
    meta = engine.ingest_pdf_bytes("multihop.pdf", pdf_path.read_bytes())

    class MultihopStubProvider(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "stub-provider"

        @property
        def model_name(self) -> str:
            return "stub-multihop"

        def generate(self, request: LLMRequest) -> LLMResult:
            if "keyword search queries" in request.system_prompt:
                return LLMResult(
                    text=json.dumps({"queries": ["largest customer net sales", "Board of Directors Chief Financial Officer"]}),
                    provider=self.provider_name,
                    model=self.model_name,
                )
            if "bridge" in request.system_prompt.lower() or "followup_queries" in request.system_prompt:
                return LLMResult(
                    text=json.dumps({"followup_queries": ["Walmart Chief Financial Officer Board of Directors"]}),
                    provider=self.provider_name,
                    model=self.model_name,
                )
            return LLMResult(
                text=json.dumps(
                    {
                        "found": True,
                        "answer": "Largest single customer is Walmart Inc. (16% of consolidated net sales), and Board Director Brett Biggs previously served as Walmart Inc.'s CFO.",
                        "citations": [
                            {
                                "chunk_id": "p1",
                                "page_number": 1,
                                "section": "Customer Concentration Note",
                                "excerpt": "Our largest single customer, Walmart Inc., accounted for 16% of consolidated net sales in FY 2025.",
                            },
                            {
                                "chunk_id": "p2",
                                "page_number": 2,
                                "section": "Board of Directors",
                                "excerpt": "Former Executive Vice President and Chief Financial Officer of Walmart Inc.",
                            },
                        ],
                    }
                ),
                provider=self.provider_name,
                model=self.model_name,
            )

    resp = engine.query(
        meta.doc_id,
        "What is the largest single customer by revenue percentage, and which Board Director previously served as that customer's CFO?",
        llm_provider=MultihopStubProvider(),
    )

    assert resp.found is True
    assert "Walmart" in resp.answer
    assert "Brett Biggs" in resp.answer
    assert len(resp.citations) == 2
    assert all(c.verified_in_source for c in resp.citations)
