"""Context-preserving, table-atomic chunking for Annual Report pages."""

from __future__ import annotations

import re

from app.models import DocumentChunk, ExtractedBlock, PageContent

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


class TablePreservingChunker:
    """Chunks extracted PDF pages without ever splitting financial tables mid-row.

    Preserves contextual metadata (section header, section breadcrumb path, source
    page numbers, and table title) on every produced `DocumentChunk`.
    """

    def __init__(
        self,
        max_chunk_chars: int = 2400,
        overlap_chars: int = 250,
        max_table_chars: int = 8000,
    ) -> None:
        self.max_chunk_chars = max(500, max_chunk_chars)
        self.overlap_chars = max(0, min(overlap_chars, self.max_chunk_chars // 2))
        self.max_table_chars = max(self.max_chunk_chars, max_table_chars)

    def chunk_pages(self, doc_id: str, pages: list[PageContent]) -> list[DocumentChunk]:
        """Convert extracted pages into table-preserving, metadata-rich chunks."""
        chunks: list[DocumentChunk] = []
        buf_blocks: list[ExtractedBlock] = []
        buf_chars = 0
        pending_overlap = ""
        pending_overlap_page: int | None = None
        last_section = ""

        def flush_narrative(keep_overlap: bool = True) -> None:
            nonlocal buf_blocks, buf_chars, pending_overlap, pending_overlap_page
            if not buf_blocks:
                return

            texts: list[str] = []
            pages_seen: list[int] = []

            if pending_overlap and buf_blocks[0].section_header == last_section:
                texts.append(pending_overlap)
                if pending_overlap_page is not None:
                    pages_seen.append(pending_overlap_page)

            for blk in buf_blocks:
                txt = f"## {blk.text}" if blk.block_type == "heading" else blk.text
                texts.append(txt)
                if blk.page_number not in pages_seen:
                    pages_seen.append(blk.page_number)

            combined = "\n\n".join(texts).strip()
            # Use the section of the substantive body block (or heading if only headings)
            body_blocks = [b for b in buf_blocks if b.block_type != "heading"]
            ref_blk = body_blocks[0] if body_blocks else buf_blocks[0]

            if combined:
                chunks.append(
                    self._make_chunk(
                        doc_id=doc_id,
                        index=len(chunks) + 1,
                        chunk_type="narrative",
                        content=combined,
                        page_numbers=pages_seen,
                        section_header=ref_blk.section_header,
                        section_path=ref_blk.section_path,
                    )
                )

            if keep_overlap and self.overlap_chars > 0 and combined:
                tail = combined[-self.overlap_chars :]
                # Snap overlap to start of a word/sentence cleanly
                space_idx = tail.find(" ")
                pending_overlap = tail[space_idx + 1 :].strip() if space_idx != -1 else tail.strip()
                pending_overlap_page = pages_seen[-1]
            else:
                pending_overlap = ""
                pending_overlap_page = None

            buf_blocks = []
            buf_chars = 0

        for page in pages:
            for blk in page.blocks:
                if blk.block_type == "table":
                    # Never mix a table into an overflowing buffer; flush narrative first
                    flush_narrative(keep_overlap=False)
                    table_chunks = self._chunk_table_block(
                        doc_id=doc_id,
                        start_index=len(chunks) + 1,
                        block=blk,
                    )
                    chunks.extend(table_chunks)
                    last_section = blk.section_header
                    continue

                if blk.block_type == "heading":
                    # Start a fresh chunk at major section changes if buffer already has content
                    if buf_blocks and blk.text != last_section:
                        flush_narrative(keep_overlap=False)
                    buf_blocks.append(blk)
                    buf_chars += len(blk.text) + 4
                    last_section = blk.section_header
                    continue

                # Narrative text block
                if blk.section_header != last_section and buf_blocks:
                    flush_narrative(keep_overlap=False)

                if len(blk.text) > self.max_chunk_chars:
                    flush_narrative(keep_overlap=False)
                    for piece in self._split_long_text(blk.text):
                        chunks.append(
                            self._make_chunk(
                                doc_id=doc_id,
                                index=len(chunks) + 1,
                                chunk_type="narrative",
                                content=piece,
                                page_numbers=[blk.page_number],
                                section_header=blk.section_header,
                                section_path=blk.section_path,
                            )
                        )
                    last_section = blk.section_header
                    continue

                if buf_blocks and (buf_chars + len(blk.text) + 2) > self.max_chunk_chars:
                    flush_narrative(keep_overlap=True)

                buf_blocks.append(blk)
                buf_chars += len(blk.text) + 2
                last_section = blk.section_header

        flush_narrative(keep_overlap=False)
        return chunks

    def _chunk_table_block(
        self,
        doc_id: str,
        start_index: int,
        block: ExtractedBlock,
    ) -> list[DocumentChunk]:
        """Keep a table atomic; only slice extraordinarily large tables on row boundaries."""
        table_title = block.table.title if block.table else None
        text = block.text.strip()

        if len(text) <= self.max_table_chars:
            return [
                self._make_chunk(
                    doc_id=doc_id,
                    index=start_index,
                    chunk_type="table",
                    content=text,
                    page_numbers=[block.page_number],
                    section_header=block.section_header,
                    section_path=block.section_path,
                    table_title=table_title,
                    contains_table=True,
                )
            ]

        # Extremely large table (> max_table_chars): split ONLY on complete table rows,
        # repeating the Markdown header + separator + title on every slice.
        lines = text.splitlines()
        title_prefix = ""
        table_lines = lines
        if lines and not lines[0].lstrip().startswith("|"):
            title_prefix = lines[0] + "\n"
            table_lines = lines[1:]

        if len(table_lines) < 3:
            return [
                self._make_chunk(
                    doc_id=doc_id,
                    index=start_index,
                    chunk_type="table",
                    content=text,
                    page_numbers=[block.page_number],
                    section_header=block.section_header,
                    section_path=block.section_path,
                    table_title=table_title,
                    contains_table=True,
                )
            ]

        header_block = f"{title_prefix}{table_lines[0]}\n{table_lines[1]}"
        body_rows = table_lines[2:]
        slices: list[DocumentChunk] = []
        current_rows: list[str] = []
        current_len = len(header_block)

        for row_line in body_rows:
            if current_rows and (current_len + len(row_line) + 1) > self.max_table_chars:
                content = header_block + "\n" + "\n".join(current_rows)
                slices.append(
                    self._make_chunk(
                        doc_id=doc_id,
                        index=start_index + len(slices),
                        chunk_type="table",
                        content=content,
                        page_numbers=[block.page_number],
                        section_header=block.section_header,
                        section_path=block.section_path,
                        table_title=table_title,
                        contains_table=True,
                    )
                )
                current_rows = []
                current_len = len(header_block)

            current_rows.append(row_line)
            current_len += len(row_line) + 1

        if current_rows:
            content = header_block + "\n" + "\n".join(current_rows)
            slices.append(
                self._make_chunk(
                    doc_id=doc_id,
                    index=start_index + len(slices),
                    chunk_type="table",
                    content=content,
                    page_numbers=[block.page_number],
                    section_header=block.section_header,
                    section_path=block.section_path,
                    table_title=table_title,
                    contains_table=True,
                )
            )

        return slices

    def _split_long_text(self, text: str) -> list[str]:
        sentences = _SENTENCE_SPLIT_RE.split(text.strip())
        if len(sentences) <= 1:
            # Fallback to word-boundary splits
            words = text.split()
            pieces: list[str] = []
            cur: list[str] = []
            cur_len = 0
            for w in words:
                if cur and cur_len + len(w) + 1 > self.max_chunk_chars:
                    pieces.append(" ".join(cur))
                    cur = []
                    cur_len = 0
                cur.append(w)
                cur_len += len(w) + 1
            if cur:
                pieces.append(" ".join(cur))
            return pieces

        pieces = []
        cur_sents: list[str] = []
        cur_len = 0
        for sent in sentences:
            if cur_sents and cur_len + len(sent) + 1 > self.max_chunk_chars:
                pieces.append(" ".join(cur_sents))
                # Overlap last sentence if it fits overlap budget
                last = cur_sents[-1]
                cur_sents = [last] if len(last) <= self.overlap_chars else []
                cur_len = len(last) if cur_sents else 0
            cur_sents.append(sent)
            cur_len += len(sent) + 1
        if cur_sents:
            pieces.append(" ".join(cur_sents))
        return pieces

    def _make_chunk(
        self,
        doc_id: str,
        index: int,
        chunk_type: str,
        content: str,
        page_numbers: list[int],
        section_header: str,
        section_path: list[str],
        table_title: str | None = None,
        contains_table: bool = False,
    ) -> DocumentChunk:
        clean_pages = sorted(set(page_numbers))
        return DocumentChunk(
            chunk_id=f"{doc_id}_c{index:04d}",
            doc_id=doc_id,
            chunk_type=chunk_type,  # type: ignore[arg-type]
            content=content,
            page_numbers=clean_pages,
            primary_page=clean_pages[0],
            section_header=section_header or "General",
            section_path=list(section_path) if section_path else [section_header or "General"],
            table_title=table_title,
            contains_table=contains_table,
            char_count=len(content),
            token_estimate=max(1, len(content) // 4),
        )
