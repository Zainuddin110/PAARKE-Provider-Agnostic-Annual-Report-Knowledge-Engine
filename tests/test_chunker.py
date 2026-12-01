"""Tests for table-preserving chunking and metadata preservation."""

from __future__ import annotations

from pathlib import Path

from app.extraction.chunker import TablePreservingChunker
from app.extraction.pdf_extractor import PyMuPDFExtractor
from tests.conftest import create_sample_annual_report_pdf


def test_tables_are_never_split_across_chunks_even_with_small_narrative_limit(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "report.pdf")
    pages = PyMuPDFExtractor().extract_pdf(pdf_path)

    # Deliberately tight narrative chunk size to prove tables remain intact
    chunker = TablePreservingChunker(max_chunk_chars=500, overlap_chars=80, max_table_chars=8000)
    chunks = chunker.chunk_pages(doc_id="doc1", pages=pages)

    table_chunks = [c for c in chunks if c.contains_table]
    assert len(table_chunks) == 3

    bs_chunk = table_chunks[0]
    assert bs_chunk.primary_page == 2
    assert "Consolidated Balance Sheet" in bs_chunk.section_header
    assert "Property, Plant and Equipment" in bs_chunk.content
    assert "Total Equity and Liabilities" in bs_chunk.content

    pl_chunk = table_chunks[1]
    assert pl_chunk.primary_page == 3
    assert "Consolidated Statement of Profit and Loss" in pl_chunk.section_header
    assert "Revenue from Operations" in pl_chunk.content
    assert "Basic Earnings Per Share" in pl_chunk.content


def test_oversized_table_splits_only_at_row_boundaries_and_repeats_headers(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "report.pdf")
    pages = PyMuPDFExtractor().extract_pdf(pdf_path)

    chunker = TablePreservingChunker(max_chunk_chars=500, overlap_chars=50, max_table_chars=550)
    chunks = chunker.chunk_pages(doc_id="doc2", pages=pages)

    pl_slices = [c for c in chunks if c.contains_table and c.primary_page == 3]
    assert len(pl_slices) >= 2
    for sl in pl_slices:
        lines = [ln for ln in sl.content.splitlines() if ln.strip().startswith("|")]
        # Every slice must start with the Markdown header and separator
        assert "Particulars" in lines[0]
        assert "---" in lines[1]
