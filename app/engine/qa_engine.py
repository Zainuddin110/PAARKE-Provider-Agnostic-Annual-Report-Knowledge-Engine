"""Audit-grade Annual Report QA Engine with multi-hop retrieval & citation verification."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from app.config import Settings
from app.engine.prompt import (
    AUDIT_SYSTEM_PROMPT,
    BRIDGE_SYSTEM_PROMPT,
    DECOMPOSE_SYSTEM_PROMPT,
    NOT_FOUND_MESSAGE,
    build_bridge_user_prompt,
    build_qa_user_prompt,
)
from app.extraction.chunker import TablePreservingChunker
from app.extraction.pdf_extractor import PyMuPDFExtractor
from app.llm.base import LLMProvider, LLMRequest
from app.llm.factory import create_llm_provider
from app.models import Citation, DocumentMetadata, QAResponse, RetrievedChunk
from app.retrieval.retriever import HybridFinancialRetriever
from app.retrieval.store import DocumentStore

_MULTIHOP_CUES_RE = re.compile(
    r"\b(?:that\s+(?:customer|company|supplier|subsidiary|director|executive|segment|bank|lender)|"
    r"and\s+(?:which|who|what|how|where)|whose|previously\s+served)\b",
    re.IGNORECASE,
)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _extract_json_payload(raw_text: str) -> dict:
    """Parse JSON from raw LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _looks_multihop(question: str) -> bool:
    if question.count("?") >= 2:
        return True
    return bool(_MULTIHOP_CUES_RE.search(question))


def _merge_retrieved(
    batches: list[list[RetrievedChunk]],
    max_total: int,
) -> list[RetrievedChunk]:
    """Merge multiple retrieval result lists round-robin to preserve diversity across hops."""
    by_id: dict[str, RetrievedChunk] = {}
    ordered_ids: list[str] = []

    max_len = max((len(b) for b in batches), default=0)
    for pos in range(max_len):
        for batch in batches:
            if pos >= len(batch):
                continue
            item = batch[pos]
            cid = item.chunk.chunk_id
            if cid not in by_id:
                by_id[cid] = item
                ordered_ids.append(cid)
            elif item.score > by_id[cid].score:
                by_id[cid] = item

    return [by_id[cid] for cid in ordered_ids[:max_total]]


class AnnualReportQAEngine:
    """End-to-end ingestion, hybrid/multi-hop retrieval, LLM querying, and audit verification."""

    def __init__(self, settings: Settings, store: DocumentStore | None = None) -> None:
        self.settings = settings
        self.store = store or DocumentStore(settings.data_dir)
        self.extractor = PyMuPDFExtractor()
        self.chunker = TablePreservingChunker(
            max_chunk_chars=settings.max_chunk_chars,
            overlap_chars=settings.chunk_overlap_chars,
        )

    def ingest_pdf_bytes(
        self,
        filename: str,
        file_bytes: bytes,
        force_reindex: bool = False,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> DocumentMetadata:
        """Save PDF locally, extract via PyMuPDF, chunk with table integrity, and index."""
        doc_id = self.store.compute_doc_id(file_bytes)
        if not force_reindex and self.store.has_index(doc_id):
            existing = self.store.get_metadata(doc_id)
            if existing is not None:
                if progress_callback is not None:
                    progress_callback(existing.total_pages, existing.total_pages, "Loaded existing index")
                return existing

        pdf_path = self.store.save_pdf_bytes(doc_id, filename, file_bytes)
        pages = self.extractor.extract_pdf(pdf_path, progress_callback=progress_callback)
        chunks = self.chunker.chunk_pages(doc_id=doc_id, pages=pages)
        return self.store.save_index(doc_id=doc_id, filename=filename, pages=pages, chunks=chunks)

    def query(
        self,
        doc_id: str,
        question: str,
        provider_override: str | None = None,
        model_override: str | None = None,
        top_k: int | None = None,
        llm_provider: LLMProvider | None = None,
        enable_multihop: bool = True,
        api_key_override: str | None = None,
    ) -> QAResponse:
        """Answer a financial question strictly from indexed PyMuPDF chunks."""
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question cannot be empty.")

        chunks = self.store.load_chunks(doc_id)
        retriever = HybridFinancialRetriever(chunks)
        k = top_k or self.settings.top_k_chunks
        initial_retrieved = retriever.retrieve(clean_q, top_k=k)

        provider = llm_provider or create_llm_provider(
            self.settings,
            provider_override=provider_override,
            model_override=model_override,
            api_key_override=api_key_override,
        )

        if not initial_retrieved and not enable_multihop:
            return QAResponse(
                question=clean_q,
                answer=NOT_FOUND_MESSAGE,
                found=False,
                citations=[],
                provider=provider.provider_name,
                model=provider.model_name,
                retrieved_chunks=[],
            )

        # Multi-hop proactive path for compound/coreference queries
        if enable_multihop and _looks_multihop(clean_q):
            return self._run_multihop_qa(clean_q, retriever, provider, initial_retrieved, k)

        if not initial_retrieved:
            return QAResponse(
                question=clean_q,
                answer=NOT_FOUND_MESSAGE,
                found=False,
                citations=[],
                provider=provider.provider_name,
                model=provider.model_name,
                retrieved_chunks=[],
            )

        # Standard single-shot path (1 LLM call)
        single_resp = self._execute_qa_call(clean_q, provider, initial_retrieved)
        if single_resp.found or not enable_multihop:
            return single_resp

        # Fallback to multi-hop decomposition if single-shot retrieval missed a link
        multihop_resp = self._run_multihop_qa(clean_q, retriever, provider, initial_retrieved, k)
        return multihop_resp

    def _run_multihop_qa(
        self,
        question: str,
        retriever: HybridFinancialRetriever,
        provider: LLMProvider,
        initial_retrieved: list[RetrievedChunk],
        k: int,
    ) -> QAResponse:
        """Decompose compound queries, resolve bridge entities, and run strict audit QA."""
        batches: list[list[RetrievedChunk]] = []
        if initial_retrieved:
            batches.append(initial_retrieved)

        sub_queries = self._plan_subqueries(question, provider)
        for sq in sub_queries[:3]:
            sub_hits = retriever.retrieve(sq, top_k=max(4, k // 2 + 1))
            if sub_hits:
                batches.append(sub_hits)

        stage1_merged = _merge_retrieved(batches, max_total=max(k + 4, 12))
        if not stage1_merged:
            return QAResponse(
                question=question,
                answer=NOT_FOUND_MESSAGE,
                found=False,
                citations=[],
                provider=provider.provider_name,
                model=provider.model_name,
                retrieved_chunks=[],
            )

        bridge_queries = self._plan_bridge_queries(question, stage1_merged, provider)
        if bridge_queries:
            hop2_batches: list[list[RetrievedChunk]] = []
            for bq in bridge_queries[:2]:
                hop2_hits = retriever.retrieve(bq, top_k=max(4, k // 2 + 1))
                if hop2_hits:
                    hop2_batches.append(hop2_hits)
            # Interleave Hop-1 and Hop-2 chunks so both links stay within context budget
            final_retrieved = _merge_retrieved(
                hop2_batches + [stage1_merged],
                max_total=max(k + 6, 14),
            )
        else:
            final_retrieved = stage1_merged

        return self._execute_qa_call(question, provider, final_retrieved)

    def _plan_subqueries(self, question: str, provider: LLMProvider) -> list[str]:
        try:
            res = provider.generate(
                LLMRequest(
                    system_prompt=DECOMPOSE_SYSTEM_PROMPT,
                    user_prompt=f"QUESTION: {question}",
                    temperature=0.0,
                    max_tokens=256,
                    json_mode=True,
                )
            )
            payload = _extract_json_payload(res.text)
            queries = payload.get("queries") or []
            return [str(q).strip() for q in queries if isinstance(q, str) and q.strip()]
        except Exception:
            return []

    def _plan_bridge_queries(
        self,
        question: str,
        stage1_retrieved: list[RetrievedChunk],
        provider: LLMProvider,
    ) -> list[str]:
        try:
            res = provider.generate(
                LLMRequest(
                    system_prompt=BRIDGE_SYSTEM_PROMPT,
                    user_prompt=build_bridge_user_prompt(question, stage1_retrieved),
                    temperature=0.0,
                    max_tokens=256,
                    json_mode=True,
                )
            )
            payload = _extract_json_payload(res.text)
            queries = payload.get("followup_queries") or []
            return [str(q).strip() for q in queries if isinstance(q, str) and q.strip()]
        except Exception:
            return []

    def _execute_qa_call(
        self,
        question: str,
        provider: LLMProvider,
        retrieved: list[RetrievedChunk],
    ) -> QAResponse:
        user_prompt = build_qa_user_prompt(question, retrieved)
        llm_result = provider.generate(
            LLMRequest(
                system_prompt=AUDIT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
                json_mode=True,
            )
        )
        return self._parse_and_verify(
            question=question,
            raw_output=llm_result.text,
            provider_name=llm_result.provider,
            model_name=llm_result.model,
            retrieved=retrieved,
        )

    def _parse_and_verify(
        self,
        question: str,
        raw_output: str,
        provider_name: str,
        model_name: str,
        retrieved: list[RetrievedChunk],
    ) -> QAResponse:
        """Parse structured LLM JSON and cross-verify citations against retrieved chunks."""
        chunk_by_id = {item.chunk.chunk_id: item.chunk for item in retrieved}
        chunks_by_page: dict[int, list] = {}
        for item in retrieved:
            for p in item.chunk.page_numbers:
                chunks_by_page.setdefault(p, []).append(item.chunk)

        try:
            payload = _extract_json_payload(raw_output)
        except Exception:
            if NOT_FOUND_MESSAGE.lower() in raw_output.lower():
                return QAResponse(
                    question=question,
                    answer=NOT_FOUND_MESSAGE,
                    found=False,
                    citations=[],
                    provider=provider_name,
                    model=model_name,
                    retrieved_chunks=retrieved,
                    raw_model_output=raw_output,
                )
            return QAResponse(
                question=question,
                answer=raw_output.strip() or NOT_FOUND_MESSAGE,
                found=bool(raw_output.strip()),
                citations=[],
                provider=provider_name,
                model=model_name,
                retrieved_chunks=retrieved,
                raw_model_output=raw_output,
            )

        answer = str(payload.get("answer", "")).strip()
        found = bool(payload.get("found", True))

        if not found or not answer or NOT_FOUND_MESSAGE.lower() in answer.lower():
            return QAResponse(
                question=question,
                answer=NOT_FOUND_MESSAGE,
                found=False,
                citations=[],
                provider=provider_name,
                model=model_name,
                retrieved_chunks=retrieved,
                raw_model_output=raw_output,
            )

        verified_citations: list[Citation] = []
        raw_citations = payload.get("citations") or []
        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            excerpt = str(item.get("excerpt", "")).strip()
            if not excerpt:
                continue
            chunk_id = str(item.get("chunk_id") or "").strip() or None
            try:
                page_num = int(item.get("page_number", 0))
            except (TypeError, ValueError):
                page_num = 0
            section = str(item.get("section") or "General").strip()

            verified = self._verify_excerpt(
                excerpt=excerpt,
                chunk_id=chunk_id,
                page_num=page_num,
                chunk_by_id=chunk_by_id,
                chunks_by_page=chunks_by_page,
            )
            verified_citations.append(
                Citation(
                    page_number=page_num,
                    section=section,
                    excerpt=excerpt,
                    chunk_id=chunk_id,
                    verified_in_source=verified,
                )
            )

        return QAResponse(
            question=question,
            answer=answer,
            found=True,
            citations=verified_citations,
            provider=provider_name,
            model=model_name,
            retrieved_chunks=retrieved,
            raw_model_output=raw_output,
        )

    def _verify_excerpt(
        self,
        excerpt: str,
        chunk_id: str | None,
        page_num: int,
        chunk_by_id: dict,
        chunks_by_page: dict,
    ) -> bool:
        """Check whether the cited excerpt matches verbatim content in the source chunk."""
        norm_excerpt = _normalize_ws(excerpt)
        if not norm_excerpt:
            return False

        candidates = []
        if chunk_id and chunk_id in chunk_by_id:
            c = chunk_by_id[chunk_id]
            if page_num == 0 or page_num in c.page_numbers:
                candidates.append(c)
        if page_num in chunks_by_page:
            candidates.extend(chunks_by_page[page_num])
        if not candidates:
            candidates = list(chunk_by_id.values())

        for cand in candidates:
            norm_source = _normalize_ws(cand.content)
            if norm_excerpt in norm_source:
                return True
            excerpt_lines = [
                _normalize_ws(ln)
                for ln in excerpt.splitlines()
                if ln.strip() and set(ln.strip()) != {"|", "-", " "}
            ]
            if excerpt_lines and all(ln in norm_source for ln in excerpt_lines):
                return True
        return False
