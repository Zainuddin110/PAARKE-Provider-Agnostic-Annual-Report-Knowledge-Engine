"""Tests for PyMuPDF-only extraction and bordered + borderless financial table integrity."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from app.extraction.pdf_extractor import PyMuPDFExtractor
from tests.conftest import create_sample_annual_report_pdf


def test_extracts_both_borderless_and_bordered_financial_tables(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "annual_report.pdf")
    extractor = PyMuPDFExtractor()
    pages = extractor.extract_pdf(pdf_path)

    assert len(pages) == 4

    # Page 1: Narrative Board's Report
    assert "Board's Report" in pages[0].section_header
    assert "18.4%" in pages[0].raw_markdown

    # Page 2: Horizontal-rule Consolidated Balance Sheet
    page2 = pages[1]
    assert len(page2.tables) == 1
    bs_table = page2.tables[0]
    assert "Consolidated Balance Sheet" in bs_table.section_header
    assert any(
        "Property, Plant and Equipment" in ln and "2,450.80" in ln and "2,110.40" in ln
        for ln in bs_table.markdown.splitlines()
    )
    assert any(
        "Long-Term Borrowings" in ln and "920.00" in ln and "810.50" in ln
        for ln in bs_table.markdown.splitlines()
    )

    # Page 3: Bordered Consolidated P&L detected via PyMuPDF find_tables
    page3 = pages[2]
    assert len(page3.tables) == 1
    pl_table = page3.tables[0]
    assert pl_table.detection_method == "pymupdf_find_tables"
    assert any(
        "Revenue from Operations" in ln and "5,420.60" in ln and "4,578.20" in ln
        for ln in pl_table.markdown.splitlines()
    )
    assert any(
        "Profit After Tax (PAT)" in ln and "739.05" in ln and "573.60" in ln
        for ln in pl_table.markdown.splitlines()
    )

    # Page 4: Pure whitespace-aligned Cash Flow table
    page4 = pages[3]
    assert len(page4.tables) == 1
    cf_table = page4.tables[0]
    assert cf_table.detection_method in ("pymupdf_find_tables", "layout_grid")
    assert "Consolidated Cash Flow Summary" in cf_table.section_header
    assert any(
        "Net Cash from Operating Activities" in ln and "892.40" in ln and "705.10" in ln
        for ln in cf_table.markdown.splitlines()
    )
    assert any(
        "Net Cash used in Investing Activities" in ln and "(410.20)" in ln and "(365.80)" in ln
        for ln in cf_table.markdown.splitlines()
    )


def test_layout_grid_fallback_preserves_borderless_table_when_find_tables_skips(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "fallback.pdf")
    extractor = PyMuPDFExtractor()

    with patch.object(extractor, "_extract_ruled_tables", return_value=None):
        pages = extractor.extract_pdf(pdf_path)

    page4 = pages[3]
    assert len(page4.tables) == 1
    cf_table = page4.tables[0]
    assert cf_table.detection_method == "layout_grid"
    assert any(
        "Net Cash from Operating Activities" in ln and "892.40" in ln and "705.10" in ln
        for ln in cf_table.markdown.splitlines()
    )


def test_handles_large_100_plus_page_report_efficiently(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "large_report.pdf", extra_filler_pages=100)
    extractor = PyMuPDFExtractor()
    pages = extractor.extract_pdf(pdf_path)

    assert len(pages) == 104
    assert len(pages[1].tables) == 1
    assert len(pages[2].tables) == 1
    assert len(pages[3].tables) == 1


def test_two_column_director_cards_preserve_column_reading_order(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "two_col.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 60), "Board of Directors", fontsize=16, fontname="helv")

    # Left column cards
    page.insert_text((50, 110), "Brett Biggs", fontsize=12, fontname="hebo")
    page.insert_text((50, 130), "Former CFO of Walmart Inc.", fontsize=10, fontname="helv")
    page.insert_text((50, 180), "Sheila Bonini", fontsize=12, fontname="hebo")
    page.insert_text((50, 200), "SVP at World Wildlife Fund.", fontsize=10, fontname="helv")

    # Right column cards at same y-coordinates
    page.insert_text((330, 110), "Christine M. McCarthy", fontsize=12, fontname="hebo")
    page.insert_text((330, 130), "Former CFO of Walt Disney Company.", fontsize=10, fontname="helv")
    page.insert_text((330, 180), "Ashley McEvoy", fontsize=12, fontname="hebo")
    page.insert_text((330, 200), "CEO of Insulet Corporation.", fontsize=10, fontname="helv")

    doc.save(str(pdf_path))
    doc.close()

    pages = PyMuPDFExtractor().extract_pdf(pdf_path)
    md = pages[0].raw_markdown
    # Each director heading must immediately precede their own bio, not the adjacent column's heading
    assert md.index("Brett Biggs") < md.index("Former CFO of Walmart Inc.") < md.index("Sheila Bonini")
    assert md.index("Christine M. McCarthy") < md.index("Former CFO of Walt Disney Company.") < md.index("Ashley McEvoy")


def test_extract_pdf_invokes_progress_callback_per_page(tmp_path: Path) -> None:
    pdf_path = create_sample_annual_report_pdf(tmp_path / "progress.pdf")
    updates: list[tuple[int, int, str]] = []
    pages = PyMuPDFExtractor().extract_pdf(
        pdf_path,
        progress_callback=lambda cur, tot, sec: updates.append((cur, tot, sec)),
    )
    assert len(pages) == 4
    assert [(u[0], u[1]) for u in updates] == [(1, 4), (2, 4), (3, 4), (4, 4)]
