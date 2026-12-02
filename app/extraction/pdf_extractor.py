"""Strict local PDF extraction using PyMuPDF (fitz) with financial table integrity.

Combines PyMuPDF's built-in `find_tables()` (for ruled/bordered tables) with a
layout-aware coordinate clustering detector (for borderless multi-column financial
statements such as Balance Sheets, P&L Statements, Cash Flows, and Notes).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import median

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:  # pragma: no cover - fallback for older PyMuPDF releases
    import fitz  # type: ignore[no-redef]

from app.extraction.chart_extractor import LocalChartExtractor
from app.models import ExtractedBlock, ExtractedTable, PageContent

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_FINANCIAL_SECTION_PATTERNS = [
    re.compile(r"\b(independent\s+auditor['’]?s\s+report)\b", re.IGNORECASE),
    re.compile(r"\b(board['’]?s\s+report|directors['’]?\s+report)\b", re.IGNORECASE),
    re.compile(r"\b(management\s+discussion\s+and\s+analysis)\b", re.IGNORECASE),
    re.compile(r"\b(corporate\s+governance\s+report)\b", re.IGNORECASE),
    re.compile(r"\b((?:consolidated|standalone)?\s*balance\s+sheet)\b", re.IGNORECASE),
    re.compile(r"\b((?:consolidated|standalone)?\s*statement\s+of\s+profit\s+and\s+loss)\b", re.IGNORECASE),
    re.compile(r"\b((?:consolidated|standalone)?\s*statement\s+of\s+cash\s+flows?|cash\s+flow\s+statement)\b", re.IGNORECASE),
    re.compile(r"\b(statement\s+of\s+changes\s+in\s+equity)\b", re.IGNORECASE),
    re.compile(r"\b(notes\s+(?:to|forming\s+part\s+of)\s+(?:the\s+)?(?:consolidated\s+|standalone\s+)?financial\s+statements)\b", re.IGNORECASE),
    re.compile(r"^\s*note\s+\d+[a-z]?\s*[:\-–.]", re.IGNORECASE),
]

_NUMERIC_CELL_RE = re.compile(
    r"^[\(\[\$₹€£¥\-–—+]?\s*\d[\d,]*(?:\.\d+)?\s*%?[\)\]]?$|^(?:nil|n\.?a\.?|[-–—]{1,3})$",
    re.IGNORECASE,
)
_UNIT_OR_YEAR_RE = re.compile(
    r"\b(?:fy\s*\d{2,4}|\d{4}\s*[-–]\s*\d{2,4}|march\s+31|31\s+march|as\s+at|year\s+ended|"
    r"crore|crores|lakh|lakhs|million|millions|billion|thousand|rupees|inr|usd|note|particulars)\b",
    re.IGNORECASE,
)


def _clean_cell_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = _CTRL_RE.sub("", str(text))
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    joined = " ".join(ln for ln in lines if ln)
    return joined.replace("|", "\\|").strip()


def _bbox_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 2.0) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 - pad or ax0 > bx1 + pad or ay1 < by0 - pad or ay0 > by1 + pad)


def _bbox_contains_center(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float], pad: float = 2.0) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def _rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Format table headers and rows into clean, LLM-friendly GitHub Markdown."""
    col_count = max([len(headers)] + [len(r) for r in rows] + [0])
    if col_count == 0:
        return ""

    norm_headers = [(headers[i] if i < len(headers) else "").strip() for i in range(col_count)]
    # If all headers are empty, synthesize generic Column headers so Markdown stays valid
    if not any(norm_headers):
        norm_headers = [f"Column {i + 1}" for i in range(col_count)]

    lines = [
        "| " + " | ".join(h or " " for h in norm_headers) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for row in rows:
        padded = [(row[i] if i < len(row) else "").strip() for i in range(col_count)]
        if any(padded):
            lines.append("| " + " | ".join(c if c else " " for c in padded) + " |")
    return "\n".join(lines)


def _is_numeric_or_dash(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    return bool(_NUMERIC_CELL_RE.match(cleaned))


class PyMuPDFExtractor:
    """Extracts structured text, headings, intact tables, and local charts via PyMuPDF."""

    def __init__(self, max_pages: int | None = None, enable_charts: bool = True) -> None:
        self.max_pages = max_pages
        self.enable_charts = enable_charts
        self.chart_extractor = LocalChartExtractor() if enable_charts else None

    def extract_pdf(
        self,
        pdf_path: str | Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> list[PageContent]:
        """Extract all pages from a local PDF strictly using PyMuPDF (fitz)."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        doc = fitz.open(str(path))
        try:
            total_pages = len(doc)
            limit = min(total_pages, self.max_pages) if self.max_pages else total_pages

            toc_by_page = self._parse_toc(doc)
            body_font_size = self._estimate_body_font_size(doc, sample_limit=min(limit, 30))

            pages: list[PageContent] = []
            current_section = "General"
            current_path: list[str] = ["General"]

            for page_idx in range(limit):
                page_num = page_idx + 1
                if page_num in toc_by_page:
                    toc_path = toc_by_page[page_num]
                    current_path = toc_path
                    current_section = toc_path[-1]

                page = doc[page_idx]
                page_content, current_section, current_path = self._extract_page(
                    doc=doc,
                    page=page,
                    page_number=page_num,
                    body_font_size=body_font_size,
                    current_section=current_section,
                    current_path=current_path,
                )
                pages.append(page_content)
                if progress_callback is not None:
                    progress_callback(page_num, limit, current_section)

            return pages
        finally:
            doc.close()

    def _parse_toc(self, doc: fitz.Document) -> dict[int, list[str]]:
        """Build a page -> hierarchical section path lookup from embedded PDF bookmarks."""
        toc = doc.get_toc(simple=True) or []
        stack: list[tuple[int, str]] = []
        by_page: dict[int, list[str]] = {}
        for level, title, page_num in toc:
            clean_title = re.sub(r"\s+", " ", str(title)).strip()
            if not clean_title or page_num <= 0:
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, clean_title))
            if page_num not in by_page:
                by_page[page_num] = [item[1] for item in stack]
        return by_page

    def _estimate_body_font_size(self, doc: fitz.Document, sample_limit: int) -> float:
        """Estimate dominant body font size across sampled pages."""
        sizes: list[float] = []
        step = max(1, len(doc) // max(1, sample_limit))
        for idx in range(0, len(doc), step):
            if len(sizes) > 4000:
                break
            page = doc[idx]
            data = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            for block in data.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if len(txt) >= 3:
                            sizes.append(round(float(span.get("size", 10.0)), 1))
        if not sizes:
            return 10.0
        # Mode weighted by occurrence approximates body text better than mean
        counts = Counter(sizes)
        top_size, _ = counts.most_common(1)[0]
        return float(top_size) if top_size > 4.0 else float(median(sizes))

    def _extract_page(
        self,
        doc: fitz.Document,
        page: fitz.Page,
        page_number: int,
        body_font_size: float,
        current_section: str,
        current_path: list[str],
    ) -> tuple[PageContent, str, list[str]]:
        incoming_section = current_section
        incoming_path = list(current_path)
        page_rect = page.rect
        page_height = float(page_rect.height) or 792.0
        page_width = float(page_rect.width) or 612.0

        # 1. Extract word coordinates once for header recovery & layout-based table detection
        words = page.get_text("words")  # (x0, y0, x1, y1, word, block_no, line_no, word_no)

        # 2. Detect ruled/grid tables via PyMuPDF find_tables()
        tables: list[ExtractedTable] = []
        table_bboxes: list[tuple[float, float, float, float]] = []

        self._extract_ruled_tables(
            page=page,
            page_number=page_number,
            section_header=current_section,
            words=words,
            tables=tables,
            table_bboxes=table_bboxes,
        )

        # 3. Extract raw text dictionary & detect borderless financial tables outside ruled regions
        text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)

        self._extract_layout_tables(
            words=words,
            page_number=page_number,
            page_width=page_width,
            page_height=page_height,
            section_header=current_section,
            existing_bboxes=table_bboxes,
            tables=tables,
            table_bboxes=table_bboxes,
        )

        # 3b. Extract vector and calibrated raster charts strictly locally (no external LLM)
        if self.chart_extractor is not None:
            chart_tables = self.chart_extractor.extract_charts(
                doc=doc,
                page=page,
                words=words,
                page_number=page_number,
                section_header=current_section,
                existing_bboxes=table_bboxes,
                start_table_index=len(tables) + 1,
            )
            for ch in chart_tables:
                tables.append(ch)
                table_bboxes.append(ch.bbox)

        # 4. Extract headings & narrative text blocks outside all table bounding boxes
        non_table_blocks: list[ExtractedBlock] = []
        printed_page_label: str | None = None

        for raw_block in text_dict.get("blocks", []):
            if raw_block.get("type") != 0:
                continue
            raw_bbox = tuple(float(v) for v in raw_block.get("bbox", (0, 0, 0, 0)))

            # Extract line-by-line text & font metadata (skipping individual lines overlapping tables)
            kept_lines: list[tuple[str, float, bool, tuple[float, float, float, float]]] = []
            for line in raw_block.get("lines", []):
                line_bbox = tuple(float(v) for v in line.get("bbox", raw_bbox))
                if any(_bbox_contains_center(tb, line_bbox) for tb in table_bboxes):
                    continue
                spans = line.get("spans", [])
                line_text = "".join(s.get("text", "") for s in spans)
                line_text = re.sub(r"\s+", " ", _CTRL_RE.sub("", line_text)).strip()
                if not line_text:
                    continue
                weighted_sizes = [
                    (float(s.get("size", body_font_size)), len(s.get("text", "").strip()))
                    for s in spans
                    if s.get("text", "").strip()
                ]
                avg_size = (
                    sum(sz * ln for sz, ln in weighted_sizes) / max(1, sum(ln for _, ln in weighted_sizes))
                    if weighted_sizes
                    else body_font_size
                )
                is_bold = any(
                    bool(s.get("flags", 0) & 16) or "bold" in str(s.get("font", "")).lower()
                    for s in spans
                    if s.get("text", "").strip()
                )
                kept_lines.append((line_text, avg_size, is_bold, line_bbox))

            if not kept_lines:
                continue

            bbox = (
                min(item[3][0] for item in kept_lines),
                min(item[3][1] for item in kept_lines),
                max(item[3][2] for item in kept_lines),
                max(item[3][3] for item in kept_lines),
            )

            combined_text = " ".join(item[0] for item in kept_lines).strip()
            # Filter tiny running headers/footers at extreme page edges
            if bbox[3] < page_height * 0.05 and len(combined_text) <= 90:
                continue
            if bbox[1] > page_height * 0.945 and len(combined_text) <= 60:
                if re.fullmatch(r"(?:page\s*)?\d{1,4}|[ivxlcdm]{1,6}", combined_text, re.IGNORECASE):
                    printed_page_label = combined_text
                continue

            block_max_size = max(item[1] for item in kept_lines)
            block_is_bold = all(item[2] for item in kept_lines)
            is_heading = self._is_heading(combined_text, block_max_size, block_is_bold, body_font_size)

            if is_heading:
                current_section = combined_text
                if len(current_path) > 1 and not self._is_major_section(combined_text):
                    current_path = [current_path[0], combined_text]
                else:
                    current_path = [combined_text]
                non_table_blocks.append(
                    ExtractedBlock(
                        block_type="heading",
                        text=combined_text,
                        page_number=page_number,
                        section_header=current_section,
                        section_path=list(current_path),
                        bbox=bbox,
                    )
                )
            else:
                # Re-join lines into clean paragraphs while preserving line breaks for short distinct lines
                para_text = self._join_paragraph_lines(kept_lines)
                non_table_blocks.append(
                    ExtractedBlock(
                        block_type="text",
                        text=para_text,
                        page_number=page_number,
                        section_header=current_section,
                        section_path=list(current_path),
                        bbox=bbox,
                    )
                )

        # 5. Attach captions/titles to tables & sort all blocks in visual reading order
        table_blocks: list[ExtractedBlock] = []
        for tbl in tables:
            tbl.section_header = self._nearest_section_above(tbl.bbox, non_table_blocks, current_section)
            if not tbl.title:
                tbl.title = self._find_table_title(tbl.bbox, non_table_blocks)
            tbl_text = f"**{tbl.title}**\n{tbl.markdown}" if tbl.title else tbl.markdown
            table_blocks.append(
                ExtractedBlock(
                    block_type="table",
                    text=tbl_text,
                    page_number=page_number,
                    section_header=tbl.section_header,
                    section_path=list(current_path),
                    bbox=tbl.bbox,
                    table=tbl,
                )
            )

        all_blocks = self._order_blocks_reading_order(non_table_blocks + table_blocks, page_width)

        # Propagate headings sequentially in reading order so every block & table gets exact section context
        running_section = incoming_section
        running_path = list(incoming_path)
        for blk in all_blocks:
            if blk.block_type == "heading":
                running_section = blk.text
                running_path = list(blk.section_path)
            else:
                blk.section_header = running_section
                blk.section_path = list(running_path)
                if blk.table is not None:
                    blk.table.section_header = running_section

        current_section = running_section
        current_path = running_path

        raw_parts: list[str] = []
        for blk in all_blocks:
            if blk.block_type == "heading":
                raw_parts.append(f"## {blk.text}")
            else:
                raw_parts.append(blk.text)

        raw_markdown = "\n\n".join(raw_parts)
        page_content = PageContent(
            page_number=page_number,
            printed_page_label=printed_page_label,
            section_header=current_section,
            section_path=list(current_path),
            blocks=all_blocks,
            tables=tables,
            raw_markdown=raw_markdown,
        )
        return page_content, current_section, current_path

    def _order_blocks_reading_order(
        self,
        blocks: list[ExtractedBlock],
        page_width: float,
    ) -> list[ExtractedBlock]:
        """Sort blocks top-to-bottom while preserving column integrity in two-column layouts."""
        if len(blocks) < 4:
            return sorted(blocks, key=lambda b: (round(b.bbox[1], 1), round(b.bbox[0], 1)))

        mid = page_width / 2.0
        # Full-width blocks span across the center gutter (with a small margin)
        def is_full_width(b: ExtractedBlock) -> bool:
            return b.bbox[0] < (mid - 25.0) and b.bbox[2] > (mid + 25.0)

        # Group contiguous non-full-width blocks separated by full-width dividers
        sorted_y = sorted(blocks, key=lambda b: (round(b.bbox[1], 1), round(b.bbox[0], 1)))
        ordered: list[ExtractedBlock] = []
        zone: list[ExtractedBlock] = []

        def flush_zone() -> None:
            nonlocal zone
            if not zone:
                return
            left = [b for b in zone if b.bbox[2] <= mid + 12.0]
            right = [b for b in zone if b.bbox[0] >= mid - 12.0 and b not in left]
            other = [b for b in zone if b not in left and b not in right]

            # Treat as two-column only if both columns have >= 2 blocks and overlap vertically
            if len(left) >= 2 and len(right) >= 2 and not other:
                left_y = (min(b.bbox[1] for b in left), max(b.bbox[3] for b in left))
                right_y = (min(b.bbox[1] for b in right), max(b.bbox[3] for b in right))
                y_overlap = min(left_y[1], right_y[1]) - max(left_y[0], right_y[0])
                if y_overlap > 20.0:
                    left.sort(key=lambda b: (round(b.bbox[1], 1), round(b.bbox[0], 1)))
                    right.sort(key=lambda b: (round(b.bbox[1], 1), round(b.bbox[0], 1)))
                    ordered.extend(left)
                    ordered.extend(right)
                    zone = []
                    return

            ordered.extend(sorted(zone, key=lambda b: (round(b.bbox[1], 1), round(b.bbox[0], 1))))
            zone = []

        for blk in sorted_y:
            if is_full_width(blk):
                flush_zone()
                ordered.append(blk)
            else:
                zone.append(blk)
        flush_zone()
        return ordered

    def _extract_ruled_tables(
        self,
        page: fitz.Page,
        page_number: int,
        section_header: str,
        words: list,
        tables: list[ExtractedTable],
        table_bboxes: list[tuple[float, float, float, float]],
    ) -> None:
        """Use PyMuPDF's native `find_tables` on pages containing vector lines/rules."""
        if not page.get_drawings():
            return
        try:
            finder = page.find_tables(strategy="lines")
        except Exception:
            return

        for idx, tbl in enumerate(finder.tables):
            raw_rows = tbl.extract()
            if not raw_rows or len(raw_rows) < 2:
                continue

            cleaned_rows: list[list[str]] = []
            for row in raw_rows:
                cleaned = [_clean_cell_text(cell) for cell in row]
                if any(cleaned):
                    cleaned_rows.append(cleaned)

            if len(cleaned_rows) < 2:
                continue

            # Drop columns that are completely empty across every row
            col_count = max(len(r) for r in cleaned_rows)
            keep_cols = [
                c
                for c in range(col_count)
                if any(c < len(r) and r[c] for r in cleaned_rows)
            ]
            if len(keep_cols) < 2:
                continue

            normalized = [[r[c] if c < len(r) else "" for c in keep_cols] for r in cleaned_rows]
            bbox = tuple(float(v) for v in tbl.bbox)

            # Split side-by-side panels accidentally merged by find_tables (wide >= 65pt actual word gap)
            split_groups = self._split_wide_column_gap(tbl, keep_cols, words)
            if len(split_groups) > 1:
                for grp in split_groups:
                    sub_norm = [[r[c] for c in grp] for r in normalized]
                    sub_headers = sub_norm[0]
                    sub_body = sub_norm[1:]
                    sub_cols = [keep_cols[c] for c in grp]
                    sub_bbox = self._subtable_bbox(tbl, sub_cols, bbox)
                    if any(_is_numeric_or_dash(cell) or bool(re.search(r"\d", cell)) for cell in sub_headers[1:]):
                        rec = self._recover_header_row_above(tbl, sub_cols, sub_bbox, words)
                        if rec is not None:
                            sub_headers, new_top = rec
                            sub_body = sub_norm
                            sub_bbox = (sub_bbox[0], min(sub_bbox[1], new_top), sub_bbox[2], sub_bbox[3])
                    tables.append(
                        ExtractedTable(
                            table_id=f"p{page_number}_t{len(tables) + 1}",
                            page_number=page_number,
                            section_header=section_header,
                            headers=sub_headers,
                            rows=sub_body,
                            markdown=_rows_to_markdown(sub_headers, sub_body),
                            bbox=sub_bbox,
                            detection_method="pymupdf_find_tables",
                        )
                    )
                    table_bboxes.append(sub_bbox)
                continue

            # If PyMuPDF's first row already contains numeric figures (e.g., NET SALES | $ 84,284),
            # recover the unbordered year/column header line immediately above the table top edge.
            if any(_is_numeric_or_dash(cell) or bool(re.search(r"\d", cell)) for cell in normalized[0][1:]):
                recovered = self._recover_header_row_above(tbl, keep_cols, bbox, words)
                if recovered is not None:
                    recovered_headers, new_top_y = recovered
                    headers = recovered_headers
                    body = normalized
                    bbox = (bbox[0], min(bbox[1], new_top_y), bbox[2], bbox[3])
                else:
                    headers = normalized[0]
                    body = normalized[1:]
            else:
                headers = normalized[0]
                body = normalized[1:]

            markdown = _rows_to_markdown(headers, body)

            table_obj = ExtractedTable(
                table_id=f"p{page_number}_t{len(tables) + 1}",
                page_number=page_number,
                section_header=section_header,
                headers=headers,
                rows=body,
                markdown=markdown,
                bbox=bbox,
                detection_method="pymupdf_find_tables",
            )
            tables.append(table_obj)
            table_bboxes.append(bbox)

    def _split_wide_column_gap(self, tbl, keep_cols: list[int], words: list) -> list[list[int]]:
        """Split a find_tables result if a >= 65pt horizontal word-gap separates >= 2-col panels."""
        if len(keep_cols) < 4 or not getattr(tbl, "rows", None):
            return [list(range(len(keep_cols)))]

        tb = tuple(float(v) for v in tbl.bbox)
        table_words = [
            (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
            for w in words
            if (tb[0] - 4.0) <= float(w[0]) and float(w[2]) <= (tb[2] + 4.0)
            and (tb[1] - 4.0) <= float(w[1]) and float(w[3]) <= (tb[3] + 4.0)
            and str(w[4]).strip()
        ]

        col_word_spans: list[tuple[float, float] | None] = []
        for col_idx in keep_cols:
            cell_boxes = [
                row.cells[col_idx]
                for row in tbl.rows
                if col_idx < len(row.cells) and row.cells[col_idx] is not None
            ]
            if not cell_boxes:
                col_word_spans.append(None)
                continue
            cx0 = min(float(c[0]) for c in cell_boxes)
            cx1 = max(float(c[2]) for c in cell_boxes)
            matched = [
                w for w in table_words
                if (cx0 - 2.0) <= ((w[0] + w[2]) / 2.0) <= (cx1 + 2.0)
            ]
            if matched:
                # Group words by visual row (y-mid) and use median row left/right edge so a single wide header doesn't bridge a gutter
                row_x0s: dict[int, list[float]] = {}
                row_x1s: dict[int, list[float]] = {}
                for w in matched:
                    rk = int(round((w[1] + w[3]) / 12.0))
                    row_x0s.setdefault(rk, []).append(w[0])
                    row_x1s.setdefault(rk, []).append(w[2])
                med_x0 = float(median([min(vals) for vals in row_x0s.values()]))
                med_x1 = float(median([max(vals) for vals in row_x1s.values()]))
                col_word_spans.append((med_x0, med_x1))
            else:
                col_word_spans.append((cx0, cx1))

        groups: list[list[int]] = [[0]]
        for i in range(1, len(keep_cols)):
            prev_span = col_word_spans[i - 1]
            cur_span = col_word_spans[i]
            if prev_span and cur_span and (cur_span[0] - prev_span[1]) >= 65.0:
                groups.append([i])
            else:
                groups[-1].append(i)

        if len(groups) > 1 and all(len(g) >= 2 for g in groups):
            return groups
        return [list(range(len(keep_cols)))]

    def _subtable_bbox(
        self,
        tbl,
        sub_cols: list[int],
        fallback: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        xs0, xs1 = [], []
        for row in tbl.rows:
            for ci in sub_cols:
                c = row.cells[ci] if ci < len(row.cells) else None
                if c is not None:
                    xs0.append(float(c[0]))
                    xs1.append(float(c[2]))
        if xs0 and xs1:
            return (min(xs0), fallback[1], max(xs1), fallback[3])
        return fallback

    def _recover_header_row_above(
        self,
        tbl,
        keep_cols: list[int],
        bbox: tuple[float, float, float, float],
        words: list,
    ) -> tuple[list[str], float] | None:
        """Recover an unruled column-header line (e.g., '2025  2024  2023') right above tbl.bbox."""
        if not getattr(tbl, "rows", None):
            return None

        # Derive x-spans for each kept column from the first detected table row
        first_row_cells = tbl.rows[0].cells
        col_x_spans: list[tuple[float, float] | None] = []
        for col_idx in keep_cols:
            cell_box = first_row_cells[col_idx] if col_idx < len(first_row_cells) else None
            if cell_box is not None:
                col_x_spans.append((float(cell_box[0]), float(cell_box[2])))
            else:
                col_x_spans.append(None)

        if not any(col_x_spans):
            return None

        # Gather words in the 24pt band directly above the table's top edge
        band_words = [
            (float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip())
            for w in words
            if (bbox[1] - 24.0) <= float(w[1]) <= (bbox[1] + 2.0)
            and float(w[3]) <= bbox[1] + 6.0
            and (bbox[0] - 12.0) <= float(w[0]) <= (bbox[2] + 12.0)
            and str(w[4]).strip()
        ]
        if not band_words:
            return None

        # Pick the lowest (closest to table top) visual line in that band
        band_words.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
        lines: list[list[tuple[float, float, float, float, str]]] = []
        for w in band_words:
            ymid = (w[1] + w[3]) / 2.0
            if not lines or abs(ymid - ((lines[-1][0][1] + lines[-1][0][3]) / 2.0)) > 4.0:
                lines.append([w])
            else:
                lines[-1].append(w)

        header_line = lines[-1]
        header_line.sort(key=lambda w: w[0])

        # Merge words into cells (gap > 11pt splits columns)
        cells: list[tuple[float, float, str]] = []
        cx0, cy0, cx1, cy1, ctxt = header_line[0]
        for w in header_line[1:]:
            if (w[0] - cx1) <= 11.0:
                cx1 = max(cx1, w[2])
                ctxt = f"{ctxt} {w[4]}"
            else:
                cells.append((cx0, cx1, ctxt.replace("|", "\\|")))
                cx0, cy0, cx1, cy1, ctxt = w
        cells.append((cx0, cx1, ctxt.replace("|", "\\|")))

        if len(cells) < 2:
            return None

        recovered = [""] * len(keep_cols)
        for cell_x0, cell_x1, txt in cells:
            ccenter = (cell_x0 + cell_x1) / 2.0
            best_idx = None
            best_dist = float("inf")
            for idx, span in enumerate(col_x_spans):
                if span is None:
                    continue
                sx0, sx1 = span
                # Overlap or nearest column center
                if cell_x0 <= sx1 + 10.0 and cell_x1 >= sx0 - 10.0:
                    dist = 0.0
                else:
                    dist = abs(ccenter - ((sx0 + sx1) / 2.0))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                recovered[best_idx] = f"{recovered[best_idx]} {txt}".strip() if recovered[best_idx] else txt

        populated = sum(1 for val in recovered if val)
        if populated < 2:
            return None
        top_y = min(w[1] for w in header_line)
        return recovered, top_y

    def _extract_layout_tables(
        self,
        words: list,
        page_number: int,
        page_width: float,
        page_height: float,
        section_header: str,
        existing_bboxes: list[tuple[float, float, float, float]],
        tables: list[ExtractedTable],
        table_bboxes: list[tuple[float, float, float, float]],
    ) -> None:
        """Detect borderless financial tables via horizontal cell gaps & column clustering."""
        # Filter out words inside already-detected ruled tables or extreme headers/footers
        filtered_words = []
        for w in words:
            x0, y0, x1, y1, text = float(w[0]), float(w[1]), float(w[2]), float(w[3]), _CTRL_RE.sub("", str(w[4]))
            if y1 < page_height * 0.05 or y0 > page_height * 0.945:
                continue
            if any(_bbox_contains_center(tb, (x0, y0, x1, y1)) for tb in existing_bboxes):
                continue
            if text.strip():
                filtered_words.append((x0, y0, x1, y1, text.strip()))

        if not filtered_words:
            return

        # Only split side-by-side layout if BOTH halves independently carry numeric financial figures
        # (so a wide single table with left-aligned labels and right-aligned numbers is never split).
        mid_x = page_width / 2.0
        left_words = [w for w in filtered_words if w[2] <= mid_x + 8.0]
        right_words = [w for w in filtered_words if w[0] >= mid_x - 8.0]
        crossing_words = [w for w in filtered_words if w[0] < mid_x - 8.0 and w[2] > mid_x + 8.0]
        left_nums = sum(1 for w in left_words if _is_numeric_or_dash(w[4]))
        right_nums = sum(1 for w in right_words if _is_numeric_or_dash(w[4]))

        if (
            len(left_words) >= 12
            and len(right_words) >= 12
            and left_nums >= 3
            and right_nums >= 3
            and len(crossing_words) <= 6
        ):
            y_left = (min(w[1] for w in left_words), max(w[3] for w in left_words))
            y_right = (min(w[1] for w in right_words), max(w[3] for w in right_words))
            if (min(y_left[1], y_right[1]) - max(y_left[0], y_right[0])) > 30.0:
                self._extract_layout_tables_in_zone(
                    left_words, page_number, page_width, section_header, tables, table_bboxes
                )
                self._extract_layout_tables_in_zone(
                    right_words, page_number, page_width, section_header, tables, table_bboxes
                )
                return

        self._extract_layout_tables_in_zone(
            filtered_words, page_number, page_width, section_header, tables, table_bboxes
        )

    def _extract_layout_tables_in_zone(
        self,
        filtered_words: list[tuple[float, float, float, float, str]],
        page_number: int,
        page_width: float,
        section_header: str,
        tables: list[ExtractedTable],
        table_bboxes: list[tuple[float, float, float, float]],
    ) -> None:
        if not filtered_words:
            return

        # Group words into horizontal visual lines by y-midpoint
        filtered_words.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
        visual_lines: list[list[tuple[float, float, float, float, str]]] = []
        for w in filtered_words:
            ymid = (w[1] + w[3]) / 2.0
            if not visual_lines:
                visual_lines.append([w])
                continue
            prev_ymid = sum((item[1] + item[3]) / 2.0 for item in visual_lines[-1]) / len(visual_lines[-1])
            if abs(ymid - prev_ymid) <= 3.5:
                visual_lines[-1].append(w)
            else:
                visual_lines.append([w])

        # Merge closely-spaced words on each line into visual cells
        row_cells_list: list[tuple[float, float, list[tuple[float, float, str]]]] = []
        for line_words in visual_lines:
            line_words.sort(key=lambda w: w[0])
            cells: list[tuple[float, float, str]] = []
            cur_x0, cur_y0, cur_x1, cur_y1, cur_txt = line_words[0]
            cur_h = max(6.0, cur_y1 - cur_y0)
            for w in line_words[1:]:
                gap = w[0] - cur_x1
                # A gap > 1.1x line height (minimum ~11pt) indicates a column boundary
                col_gap_threshold = max(11.0, cur_h * 1.15)
                if gap <= col_gap_threshold:
                    cur_x1 = max(cur_x1, w[2])
                    cur_y0 = min(cur_y0, w[1])
                    cur_y1 = max(cur_y1, w[3])
                    cur_txt = f"{cur_txt} {w[4]}"
                else:
                    cells.append((cur_x0, cur_x1, cur_txt.replace("|", "\\|")))
                    cur_x0, cur_y0, cur_x1, cur_y1, cur_txt = w
                    cur_h = max(6.0, cur_y1 - cur_y0)
            cells.append((cur_x0, cur_x1, cur_txt.replace("|", "\\|")))

            line_y0 = min(w[1] for w in line_words)
            line_y1 = max(w[3] for w in line_words)
            row_cells_list.append((line_y0, line_y1, cells))

        # Identify contiguous groups of tabular rows
        def is_tabular_line(cells: list[tuple[float, float, str]]) -> bool:
            if len(cells) < 2:
                return False
            num_count = sum(1 for _, _, txt in cells[1:] if _is_numeric_or_dash(txt))
            if num_count >= 1:
                return True
            joined = " ".join(txt for _, _, txt in cells)
            if len(cells) >= 2 and _UNIT_OR_YEAR_RE.search(joined) and len(joined) < 150:
                return True
            return False

        regions: list[list[tuple[float, float, list[tuple[float, float, str]]]]] = []
        i = 0
        n = len(row_cells_list)
        while i < n:
            y0, y1, cells = row_cells_list[i]
            if not is_tabular_line(cells):
                i += 1
                continue

            region = [row_cells_list[i]]
            # Look one line above for a single-cell unit/header or multi-column header
            if i > 0 and len(row_cells_list[i - 1][2]) >= 2:
                prev_y1 = row_cells_list[i - 1][1]
                if (y0 - prev_y1) <= 22.0 and not regions_contain(regions, row_cells_list[i - 1]):
                    region.insert(0, row_cells_list[i - 1])

            j = i + 1
            while j < n:
                ny0, ny1, ncells = row_cells_list[j]
                dy = ny0 - region[-1][1]
                if dy > 26.0:
                    break
                if is_tabular_line(ncells):
                    region.append(row_cells_list[j])
                    j += 1
                elif len(ncells) == 1 and len(ncells[0][2]) <= 70 and (j + 1 < n and is_tabular_line(row_cells_list[j + 1][2])):
                    # Section subheader inside a financial table (e.g., "Non-Current Assets")
                    region.append(row_cells_list[j])
                    j += 1
                else:
                    break

            if self._validate_table_region(region, page_width):
                regions.append(region)
            i = max(i + 1, j)

        for region in regions:
            table_obj = self._build_table_from_region(region, page_number, section_header, len(tables) + 1)
            if table_obj:
                tables.append(table_obj)
                table_bboxes.append(table_obj.bbox)

    def _validate_table_region(
        self,
        region: list[tuple[float, float, list[tuple[float, float, str]]]],
        page_width: float,
    ) -> bool:
        """Ensure region represents a genuine financial/data table, not two-column prose."""
        if len(region) < 3:
            return False
        multi_col_rows = [r for r in region if len(r[2]) >= 2]
        if len(multi_col_rows) < 2:
            return False
        numeric_rows = sum(
            1 for _, _, cells in multi_col_rows if any(_is_numeric_or_dash(txt) for _, _, txt in cells[1:])
        )
        if numeric_rows < 2:
            return False
        # Guard against 2-column prose articles: in financial tables, rightmost columns are compact
        right_col_lengths = [len(cells[-1][2]) for _, _, cells in multi_col_rows]
        if median(right_col_lengths) > 35:
            return False
        return True

    def _build_table_from_region(
        self,
        region: list[tuple[float, float, list[tuple[float, float, str]]]],
        page_number: int,
        section_header: str,
        table_index: int,
    ) -> ExtractedTable | None:
        """Align cells across rows into consistent column slots and render Markdown."""
        # Collect x-intervals of all non-empty cells from multi-column rows to discover column slots
        intervals: list[tuple[float, float]] = []
        for _, _, cells in region:
            if len(cells) >= 2:
                for x0, x1, _ in cells:
                    intervals.append((x0, x1))

        if not intervals:
            return None

        # Cluster x-intervals into column bands (merge intervals that overlap significantly)
        intervals.sort(key=lambda iv: iv[0])
        col_bands: list[list[float]] = []
        for x0, x1 in intervals:
            placed = False
            for band in col_bands:
                # Overlap or close proximity within 6pt
                if x0 <= band[1] + 6.0 and x1 >= band[0] - 6.0:
                    band[0] = min(band[0], x0)
                    band[1] = max(band[1], x1)
                    placed = True
                    break
            if not placed:
                col_bands.append([x0, x1])

        if len(col_bands) < 2:
            return None

        col_bands.sort(key=lambda b: b[0])
        col_centers = [(b[0] + b[1]) / 2.0 for b in col_bands]

        grid: list[list[str]] = []
        all_x0: list[float] = []
        all_x1: list[float] = []
        for _, _, cells in region:
            row_vals = [""] * len(col_bands)
            for cx0, cx1, txt in cells:
                all_x0.append(cx0)
                all_x1.append(cx1)
                ccenter = (cx0 + cx1) / 2.0
                # Prefer overlapping band, else nearest band center
                best_idx = None
                best_overlap = -1.0
                for idx, (bx0, bx1) in enumerate(col_bands):
                    ov = min(cx1, bx1) - max(cx0, bx0)
                    if ov > best_overlap:
                        best_overlap = ov
                        best_idx = idx
                if best_idx is None or best_overlap < -4.0:
                    best_idx = min(range(len(col_bands)), key=lambda idx: abs(ccenter - col_centers[idx]))
                row_vals[best_idx] = f"{row_vals[best_idx]} {txt}".strip() if row_vals[best_idx] else txt
            if any(row_vals):
                grid.append(row_vals)

        if len(grid) < 2:
            return None

        # Drop empty columns
        keep_cols = [c for c in range(len(col_bands)) if any(r[c] for r in grid)]
        if len(keep_cols) < 2:
            return None
        grid = [[r[c] for c in keep_cols] for r in grid]

        headers = grid[0]
        rows = grid[1:]
        markdown = _rows_to_markdown(headers, rows)
        bbox = (min(all_x0), region[0][0], max(all_x1), region[-1][1])

        return ExtractedTable(
            table_id=f"p{page_number}_t{table_index}",
            page_number=page_number,
            section_header=section_header,
            headers=headers,
            rows=rows,
            markdown=markdown,
            bbox=bbox,
            detection_method="layout_grid",
        )

    def _is_heading(self, text: str, font_size: float, is_bold: bool, body_size: float) -> bool:
        if len(text) > 130 or len(text) < 3:
            return False
        if _is_numeric_or_dash(text):
            return False
        if any(pat.search(text) for pat in _FINANCIAL_SECTION_PATTERNS):
            return True
        if font_size >= body_size * 1.18 and not text.endswith("."):
            return True
        if is_bold and len(text) <= 85 and not text.endswith((".", ",", ";")) and not re.search(r"\d+\.\d{2}", text):
            return True
        return False

    def _is_major_section(self, text: str) -> bool:
        return any(pat.search(text) for pat in _FINANCIAL_SECTION_PATTERNS[:9])

    def _join_paragraph_lines(self, lines: list[tuple[str, float, bool, tuple[float, float, float, float]]]) -> str:
        parts: list[str] = []
        for txt, _, _, _ in lines:
            if not parts:
                parts.append(txt)
            elif parts[-1].endswith("-") and not parts[-1].endswith(" -"):
                parts[-1] = parts[-1][:-1] + txt
            else:
                parts.append(txt)
        return " ".join(parts)

    def _find_table_title(
        self,
        table_bbox: tuple[float, float, float, float],
        non_table_blocks: list[ExtractedBlock],
    ) -> str | None:
        """Find a short caption/unit line immediately above the table."""
        candidates = [
            b
            for b in non_table_blocks
            if b.bbox[3] <= table_bbox[1] + 2.0 and (table_bbox[1] - b.bbox[3]) <= 42.0 and len(b.text) <= 140
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda b: b.bbox[3], reverse=True)
        return candidates[0].text

    def _nearest_section_above(
        self,
        table_bbox: tuple[float, float, float, float],
        non_table_blocks: list[ExtractedBlock],
        fallback: str,
    ) -> str:
        headings_above = [
            b for b in non_table_blocks if b.block_type == "heading" and b.bbox[1] <= table_bbox[1]
        ]
        if headings_above:
            headings_above.sort(key=lambda b: b.bbox[1], reverse=True)
            return headings_above[0].text
        return fallback


def regions_contain(
    regions: list[list[tuple[float, float, list[tuple[float, float, str]]]]],
    row_item: tuple[float, float, list[tuple[float, float, str]]],
) -> bool:
    return any(row_item in reg for reg in regions)
