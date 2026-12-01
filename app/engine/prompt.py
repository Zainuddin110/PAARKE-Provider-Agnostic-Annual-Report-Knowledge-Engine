"""Audit-grade prompt templates enforcing strict grounding, multi-hop search, and verbatim citations."""

from __future__ import annotations

from app.models import RetrievedChunk

NOT_FOUND_MESSAGE = "Information not found in the provided document"

AUDIT_SYSTEM_PROMPT = f"""You are an audit-grade financial analyst and document verification engine.
Your sole responsibility is to answer user questions about a corporate Annual Report using EXCLUSIVELY the extracted text and Markdown tables provided in the CONTEXT section below.

STRICT AUDIT RULES:
1. ZERO HALLUCINATION: Do NOT use internal training knowledge, assumptions, external facts, or unstated calculations. Only state facts and numbers explicitly present in the provided CONTEXT chunks.
2. MISSING OR AMBIGUOUS INFORMATION: If the requested information is absent, incomplete, or ambiguous in the provided CONTEXT, you MUST return:
   - "found": false
   - "answer": "{NOT_FOUND_MESSAGE}"
   - "citations": []
3. MANDATORY CITATIONS: When information IS found ("found": true), every numerical figure and factual claim in your answer MUST be supported by one or more citations referencing the exact `chunk_id`, exact `page_number`, `section`, and a VERBATIM `excerpt` copied directly from the CONTEXT (either the exact sentence(s) or exact Markdown table header + relevant rows).
4. FINANCIAL PRECISION: Always preserve exact units (e.g., INR Crores, $ Millions, %), fiscal year column headings (e.g., FY 2023-24 vs FY 2022-23), and negative/bracketed accounting notation. Never mix up Consolidated vs. Standalone figures—explicitly specify which one is cited.
5. MULTI-HOP SYNTHESIS: If the question connects multiple facts across different pages/sections (e.g., identifying an entity in one section and finding details about that entity in another), synthesize them clearly ONLY when both links are explicitly present in the CONTEXT, and include citations for every link in the chain.
6. OUTPUT FORMAT: Respond with a single valid JSON object matching this exact schema (no extra commentary outside JSON):
{{
  "found": true,
  "answer": "Concise, audit-grade answer citing exact figures, units, and periods.",
  "citations": [
    {{
      "chunk_id": "exact chunk_id from context",
      "page_number": 42,
      "section": "exact section header from context",
      "excerpt": "exact verbatim text or markdown table excerpt copied from the chunk"
    }}
  ]
}}"""

DECOMPOSE_SYSTEM_PROMPT = """You are a financial document search planner.
Given a user question about a corporate Annual Report, generate 2 to 3 short, focused keyword search queries (suitable for lexical/BM25 search) to locate each independent fact needed to answer the question.
Use domain-appropriate Annual Report terms (e.g., "net sales", "largest customer", "Board of Directors", "Chief Financial Officer", "consolidated balance sheet").
Respond ONLY with valid JSON: {"queries": ["query 1", "query 2"]}"""

BRIDGE_SYSTEM_PROMPT = """You are a multi-hop financial search planner.
Inspect the user's question and the retrieved Annual Report excerpts below.
Determine if answering the full question requires a follow-up search using a specific entity name, person, subsidiary, note number, or figure discovered in the excerpts (for example, discovering a customer's name like "Walmart" in one excerpt and needing to search for that customer's name in the Board of Directors section).
If a follow-up search is needed, return 1 to 2 targeted keyword search queries that include the discovered entity/term.
If all needed facts are already present or no bridge entity was discovered, return an empty list.
Respond ONLY with valid JSON: {"followup_queries": ["query with discovered entity"]}"""


def format_chunks_context(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit audit metadata headers."""
    context_sections: list[str] = []
    for item in retrieved:
        c = item.chunk
        pages_str = ", ".join(str(p) for p in c.page_numbers)
        table_note = f" | TABLE_TITLE: {c.table_title}" if c.table_title else ""
        header = (
            f"=== CHUNK_ID: {c.chunk_id} | PAGE(S): {pages_str} | "
            f"SECTION: {c.section_header} | TYPE: {c.chunk_type}{table_note} ==="
        )
        context_sections.append(f"{header}\n{c.content}")
    return "\n\n".join(context_sections)


def build_qa_user_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks and user question into a deterministic prompt."""
    joined_context = format_chunks_context(retrieved)
    return (
        f"CONTEXT FROM ANNUAL REPORT (EXTRACTED VIA PYMUPDF):\n"
        f"{joined_context}\n\n"
        f"USER QUESTION:\n{question.strip()}\n\n"
        f"Return your strict JSON audit response now."
    )


def build_bridge_user_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Format Stage-1 excerpts so the LLM can propose entity-bridged follow-up queries."""
    joined_context = format_chunks_context(retrieved)
    return (
        f"USER QUESTION:\n{question.strip()}\n\n"
        f"RETRIEVED EXCERPTS SO FAR:\n{joined_context}\n\n"
        f"Return JSON with any needed followup_queries."
    )
