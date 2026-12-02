"""Unit tests for 100% local vector & OCR-calibrated raster chart extraction."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from app.extraction.chart_extractor import LocalChartExtractor
from app.extraction.pdf_extractor import PyMuPDFExtractor


def test_vector_bar_chart_extracts_exact_calibrated_values(tmp_path: Path) -> None:
    pdf_path = tmp_path / "vector_chart.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    page.insert_text((120, 90), "Annual Revenue Trend (USD Millions)", fontsize=14, fontname="helv")

    # Y-axis ticks from 0 at y=350 to 400 at y=150 (0.5 pt per unit -> 2 units per pt)
    for val, y in [(400, 150), (300, 200), (200, 250), (100, 300), (0, 350)]:
        page.insert_text((65, y + 4), str(val), fontsize=10, fontname="helv")

    # Draw exact vector bars: FY22=150 (top=275), FY23=240 (top=230), FY24=320 (top=190), FY25=380 (top=160)
    bars = [("FY22", 140, 275, 150), ("FY23", 210, 230, 240), ("FY24", 280, 190, 320), ("FY25", 350, 160, 380)]
    for label, x0, y_top, _ in bars:
        page.draw_rect(pymupdf.Rect(x0, y_top, x0 + 32, 350), color=(0.1, 0.3, 0.7), fill=(0.15, 0.4, 0.85))
        page.insert_text((x0 + 2, 366), label, fontsize=10, fontname="helv")

    doc.save(str(pdf_path))
    doc.close()

    pages = PyMuPDFExtractor().extract_pdf(pdf_path)
    chart_tables = [t for t in pages[0].tables if t.detection_method == "vector_chart"]
    assert len(chart_tables) == 1
    rows = {r[0]: float(r[1]) for r in chart_tables[0].rows}
    assert abs(rows["FY22"] - 150.0) <= 2.5
    assert abs(rows["FY23"] - 240.0) <= 2.5
    assert abs(rows["FY24"] - 320.0) <= 2.5
    assert abs(rows["FY25"] - 380.0) <= 2.5


def test_raster_multiseries_line_chart_calibrated_accuracy(tmp_path: Path) -> None:
    # Render a clean 900x520 PNG line chart with known series values and embed in a PDF
    w, h = 900, 520
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)

    draw.text((220, 18), "Five-Year Revenue vs Target ($B)", fill=(15, 15, 15), font=font)

    # Y-axis: 200 at y=80, 100 at y=380 -> 3.0 px per unit
    y_top, y_bot = 80, 380
    for val in [200, 180, 160, 140, 120, 100]:
        py = int(y_bot - (val - 100) * 3.0)
        draw.line([(95, py), (830, py)], fill=(220, 220, 220), width=1)
        draw.text((32, py - 10), f"${val}", fill=(20, 20, 20), font=font)

    years = [("2021", 130), ("2022", 300), ("2023", 470), ("2024", 640), ("2025", 810)]
    for yr, px in years:
        draw.text((px - 18, 396), yr, fill=(20, 20, 20), font=font)

    actual = [110, 132, 150, 174, 192]
    target = [115, 125, 145, 162, 180]

    def to_pts(vals: list[int]) -> list[tuple[int, int]]:
        return [(px, int(y_bot - (v - 100) * 3.0)) for (_, px), v in zip(years, vals)]

    draw.line(to_pts(actual), fill=(20, 40, 210), width=5)
    draw.line(to_pts(target), fill=(190, 35, 35), width=5)

    # Legend swatches & labels
    draw.line([(200, 465), (240, 465)], fill=(20, 40, 210), width=6)
    draw.text((248, 454), "Actual", fill=(15, 15, 15), font=font)
    draw.line([(450, 465), (490, 465)], fill=(190, 35, 35), width=6)
    draw.text((498, 454), "Target", fill=(15, 15, 15), font=font)

    buf = BytesIO()
    img.save(buf, format="PNG")

    pdf_path = tmp_path / "raster_chart.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(45, 100, 565, 400), stream=buf.getvalue())
    doc.save(str(pdf_path))
    doc.close()

    pages = PyMuPDFExtractor().extract_pdf(pdf_path)
    chart_tables = [t for t in pages[0].tables if t.detection_method == "raster_chart_ocr"]
    assert len(chart_tables) == 1
    tbl = chart_tables[0]
    assert len(tbl.rows) == 5

    for idx, expected_actual in enumerate(actual):
        # Parse calibrated value like "~$110.2"
        measured = float(tbl.rows[idx][1].replace("~", "").replace("$", ""))
        assert abs(measured - expected_actual) <= 3.5


def test_decorative_photo_is_rejected_by_chart_detector(tmp_path: Path) -> None:
    # Create a noisy colorful photo-like gradient image (non-uniform background)
    import numpy as np

    rng = np.random.default_rng(7)
    arr = rng.integers(30, 210, size=(300, 400, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")

    pdf_path = tmp_path / "photo.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(50, 100, 450, 400), stream=buf.getvalue())
    doc.save(str(pdf_path))
    doc.close()

    pages = PyMuPDFExtractor().extract_pdf(pdf_path)
    assert [t for t in pages[0].tables if t.detection_method == "raster_chart_ocr"] == []
