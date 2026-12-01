"""Persistent JSON index store for extracted Annual Report documents and chunks."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from app.models import DocumentChunk, DocumentMetadata, PageContent


class DocumentStore:
    """Stores extracted pages, chunks, and metadata locally per document hash."""

    def __init__(self, data_dir: str | Path) -> None:
        self.root = Path(data_dir)
        self.uploads_dir = self.root / "uploads"
        self.index_dir = self.root / "index"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_doc_id(file_bytes: bytes) -> str:
        return hashlib.sha256(file_bytes).hexdigest()[:16]

    def save_pdf_bytes(self, doc_id: str, filename: str, file_bytes: bytes) -> Path:
        safe_name = Path(filename).name
        target = self.uploads_dir / f"{doc_id}_{safe_name}"
        target.write_bytes(file_bytes)
        return target

    def save_index(
        self,
        doc_id: str,
        filename: str,
        pages: list[PageContent],
        chunks: list[DocumentChunk],
    ) -> DocumentMetadata:
        sections: list[str] = []
        seen_sections: set[str] = set()
        total_tables = 0
        for p in pages:
            total_tables += len(p.tables)
            for b in p.blocks:
                sec = b.section_header.strip()
                if sec and sec not in seen_sections:
                    seen_sections.add(sec)
                    sections.append(sec)

        metadata = DocumentMetadata(
            doc_id=doc_id,
            filename=Path(filename).name,
            total_pages=len(pages),
            total_tables=total_tables,
            total_chunks=len(chunks),
            sections=sections,
            indexed_at=datetime.now(timezone.utc).isoformat(),
        )

        doc_dir = self.index_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / "metadata.json").write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        (doc_dir / "chunks.json").write_text(
            json.dumps([c.model_dump() for c in chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (doc_dir / "pages.json").write_text(
            json.dumps([p.model_dump() for p in pages], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return metadata

    def has_index(self, doc_id: str) -> bool:
        doc_dir = self.index_dir / doc_id
        return (doc_dir / "metadata.json").exists() and (doc_dir / "chunks.json").exists()

    def get_metadata(self, doc_id: str) -> DocumentMetadata | None:
        meta_path = self.index_dir / doc_id / "metadata.json"
        if not meta_path.exists():
            return None
        return DocumentMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))

    def load_chunks(self, doc_id: str) -> list[DocumentChunk]:
        chunks_path = self.index_dir / doc_id / "chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"No indexed chunks found for document '{doc_id}'")
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        return [DocumentChunk.model_validate(item) for item in raw]

    def load_pages(self, doc_id: str) -> list[PageContent]:
        pages_path = self.index_dir / doc_id / "pages.json"
        if not pages_path.exists():
            raise FileNotFoundError(f"No indexed pages found for document '{doc_id}'")
        raw = json.loads(pages_path.read_text(encoding="utf-8"))
        return [PageContent.model_validate(item) for item in raw]

    def list_documents(self) -> list[DocumentMetadata]:
        docs: list[DocumentMetadata] = []
        if not self.index_dir.exists():
            return docs
        for child in self.index_dir.iterdir():
            meta_file = child / "metadata.json"
            if child.is_dir() and meta_file.exists():
                try:
                    docs.append(DocumentMetadata.model_validate_json(meta_file.read_text(encoding="utf-8")))
                except Exception:
                    continue
        docs.sort(key=lambda d: d.indexed_at, reverse=True)
        return docs

    def delete_document(self, doc_id: str) -> bool:
        doc_dir = self.index_dir / doc_id
        existed = doc_dir.exists()
        if existed:
            for item in doc_dir.iterdir():
                item.unlink(missing_ok=True)
            doc_dir.rmdir()
        for up in self.uploads_dir.glob(f"{doc_id}_*"):
            up.unlink(missing_ok=True)
        return existed
