"""Domain data models for extracted PDF content, chunks, citations, and QA responses."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ExtractedTable(BaseModel):
    """Structured representation of a financial or data table extracted from a PDF page."""

    table_id: str
    page_number: int
    section_header: str = "General"
    title: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    markdown: str
    bbox: tuple[float, float, float, float]
    detection_method: Literal[
        "pymupdf_find_tables",
        "layout_grid",
        "vector_chart",
        "raster_chart_ocr",
    ] = "pymupdf_find_tables"


class ExtractedBlock(BaseModel):
    """A single ordered block (heading, narrative paragraph, or table) on a PDF page."""

    block_type: Literal["heading", "text", "table"]
    text: str
    page_number: int
    section_header: str = "General"
    section_path: list[str] = Field(default_factory=list)
    bbox: tuple[float, float, float, float]
    table: ExtractedTable | None = None


class PageContent(BaseModel):
    """All extracted content for a single physical PDF page."""

    page_number: int
    printed_page_label: str | None = None
    section_header: str = "General"
    section_path: list[str] = Field(default_factory=list)
    blocks: list[ExtractedBlock] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    raw_markdown: str = ""


class DocumentChunk(BaseModel):
    """Context-preserving chunk stored in the search index (never splits a table)."""

    chunk_id: str
    doc_id: str
    chunk_type: Literal["narrative", "table", "mixed"]
    content: str
    page_numbers: list[int]
    primary_page: int
    section_header: str = "General"
    section_path: list[str] = Field(default_factory=list)
    table_title: str | None = None
    contains_table: bool = False
    char_count: int = 0
    token_estimate: int = 0


class DocumentMetadata(BaseModel):
    """Metadata summary for an indexed Annual Report PDF."""

    doc_id: str
    filename: str
    total_pages: int
    total_tables: int
    total_chunks: int
    sections: list[str] = Field(default_factory=list)
    indexed_at: str


class Citation(BaseModel):
    """Strict audit-trail citation linking an answer claim to exact PDF page & excerpt."""

    page_number: int
    section: str
    excerpt: str
    chunk_id: str | None = None
    verified_in_source: bool = False


class RetrievedChunk(BaseModel):
    """Chunk returned by the hybrid retriever with scoring breakdown."""

    chunk: DocumentChunk
    score: float
    bm25_score: float = 0.0
    tfidf_score: float = 0.0
    metadata_boost: float = 0.0


class QAResponse(BaseModel):
    """Final structured response returned by the QA Engine."""

    question: str
    answer: str
    found: bool
    citations: list[Citation] = Field(default_factory=list)
    provider: str
    model: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    raw_model_output: str | None = None
