"""Provider-agnostic hybrid retriever (BM25 + TF-IDF Cosine + Financial Metadata Boost).

Requires zero external embedding API keys so retrieval works identically regardless
of whether OpenAI, Google Gemini, or Anthropic Claude is selected.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from app.models import DocumentChunk, RetrievedChunk

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "this", "to", "was", "were", "what", "when", "where", "which",
        "who", "will", "with", "would", "could", "should", "how", "does", "did",
        "do", "can", "about", "into", "over", "under", "between", "during",
        "any", "all", "each", "their", "there", "these", "those", "they", "you",
        "your", "our", "we", "me", "my",
    }
)

_QUANT_QUERY_TERMS = frozenset(
    {
        "revenue", "income", "profit", "loss", "ebitda", "margin", "assets",
        "liabilities", "equity", "debt", "borrowings", "cash", "flow", "dividend",
        "eps", "earnings", "tax", "depreciation", "amortization", "capex",
        "receivables", "payables", "inventory", "balance", "sheet", "statement",
        "consolidated", "standalone", "fy", "yoy", "crore", "crores", "million",
        "lakhs", "ratio", "total", "figures", "amount", "cost", "expenses",
        "operating", "segment", "reserve", "reserves", "surplus", "share",
    }
)

_PAGE_HINT_RE = re.compile(r"\b(?:page|pg|p\.?)\s*(\d{1,4})\b", re.IGNORECASE)
_NOTE_HINT_RE = re.compile(r"\bnote\s+(\d+[a-z]?)\b", re.IGNORECASE)

_FINANCIAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("sales", "turnover", "income"),
    "revenues": ("sales", "turnover", "income"),
    "sales": ("revenue", "turnover"),
    "profit": ("earnings", "income", "pat"),
    "profits": ("earnings", "income", "pat"),
    "earnings": ("profit", "income"),
    "debt": ("borrowings", "liabilities"),
    "borrowings": ("debt", "loans"),
    "company": ("corporation", "registrant", "charter"),
    "eps": ("earnings", "share", "diluted", "basic"),
    "cfo": ("chief", "financial", "officer"),
    "ceo": ("chief", "executive", "officer"),
    "director": ("directors", "board"),
    "directors": ("director", "board"),
    "percentage": ("percent",),
}


def expand_query_tokens(tokens: list[str]) -> dict[str, float]:
    """Return weighted query tokens with mild financial-synonym expansion."""
    weights: dict[str, float] = {}
    for tok in tokens:
        weights[tok] = max(weights.get(tok, 0.0), 1.0)
        for syn in _FINANCIAL_SYNONYMS.get(tok, ()):
            weights[syn] = max(weights.get(syn, 0.0), 0.45)
    return weights


def tokenize_financial_text(text: str) -> list[str]:
    """Tokenize text while preserving numbers, FY indicators, and financial symbols."""
    lowered = text.lower()
    # Normalize comma-separated numbers (14,520.50 -> 14520.50) so numeric lookups match
    lowered = re.sub(r"(?<=\d),(?=\d)", "", lowered)
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS or len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
        # Also emit split sub-tokens for hyphenated/slashed terms like 2023-24 or note-14
        if "-" in tok or "/" in tok:
            for sub in re.split(r"[-/]", tok):
                if sub and sub not in _STOPWORDS and (len(sub) > 1 or sub.isdigit()):
                    tokens.append(sub)
    return tokens


class HybridFinancialRetriever:
    """In-memory BM25 + TF-IDF cosine + metadata-aware retriever over DocumentChunks."""

    def __init__(self, chunks: list[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.num_docs = len(chunks)

        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._meta_tokens: list[set[str]] = []

        for chunk in chunks:
            full_text = f"{chunk.section_header} {chunk.table_title or ''} {chunk.content}"
            tokens = tokenize_financial_text(full_text)
            tf = Counter(tokens)
            self._doc_tokens.append(tokens)
            self._doc_tf.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                self._df[term] += 1

            meta_text = f"{chunk.section_header} {' '.join(chunk.section_path)} {chunk.table_title or ''}"
            self._meta_tokens.append(set(tokenize_financial_text(meta_text)))

        self._avg_dl = (sum(self._doc_lens) / self.num_docs) if self.num_docs else 1.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self._df.items()
        }

        # Precompute normalized TF-IDF vectors for fast cosine similarity
        self._tfidf_norms: list[float] = []
        self._tfidf_vecs: list[dict[str, float]] = []
        for tf in self._doc_tf:
            vec: dict[str, float] = {}
            sq_sum = 0.0
            for term, count in tf.items():
                weight = (1.0 + math.log(count)) * self._idf.get(term, 0.0)
                vec[term] = weight
                sq_sum += weight * weight
            self._tfidf_vecs.append(vec)
            self._tfidf_norms.append(math.sqrt(sq_sum) if sq_sum > 0 else 1.0)

    def retrieve(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        """Retrieve top_k most relevant chunks using RRF + financial metadata boosts."""
        if not self.chunks:
            return []

        q_tokens = tokenize_financial_text(query)
        if not q_tokens:
            return []

        q_weights = expand_query_tokens(q_tokens)
        q_set = set(q_weights.keys())
        is_quant_query = bool(q_set & _QUANT_QUERY_TERMS) or any(any(c.isdigit() for c in t) for t in q_tokens)
        page_hints = {int(m.group(1)) for m in _PAGE_HINT_RE.finditer(query)}
        note_hints = {m.group(1).lower() for m in _NOTE_HINT_RE.finditer(query)}

        # Compute query TF-IDF vector
        q_tf = Counter(q_tokens)
        q_vec: dict[str, float] = {}
        q_sq = 0.0
        for term, term_weight in q_weights.items():
            if term in self._idf:
                cnt = max(1, q_tf.get(term, 1))
                w = term_weight * (1.0 + math.log(cnt)) * self._idf[term]
                q_vec[term] = w
                q_sq += w * w
        q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0

        bm25_scores: list[float] = [0.0] * self.num_docs
        tfidf_scores: list[float] = [0.0] * self.num_docs
        meta_boosts: list[float] = [0.0] * self.num_docs

        for idx in range(self.num_docs):
            tf = self._doc_tf[idx]
            dl = self._doc_lens[idx] or 1

            # 1. BM25 score
            b_score = 0.0
            for term, term_weight in q_weights.items():
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                b_score += term_weight * idf * ((freq * (self.k1 + 1.0)) / denom)
            bm25_scores[idx] = b_score

            # 2. TF-IDF cosine score
            if q_vec:
                dot = sum(w * self._tfidf_vecs[idx].get(t, 0.0) for t, w in q_vec.items())
                tfidf_scores[idx] = dot / (q_norm * self._tfidf_norms[idx])

            # 3. Metadata / Table / Note / Page boosts
            chunk = self.chunks[idx]
            boost = 0.0
            meta_overlap = len(q_set & self._meta_tokens[idx])
            if meta_overlap > 0:
                boost += 0.12 * min(meta_overlap, 4)

            if is_quant_query and chunk.contains_table:
                boost += 0.18

            if page_hints and any(p in page_hints for p in chunk.page_numbers):
                boost += 0.45

            if note_hints:
                sec_lower = f"{chunk.section_header} {chunk.table_title or ''}".lower()
                for nh in note_hints:
                    if re.search(rf"\bnote\s+{re.escape(nh)}\b", sec_lower):
                        boost += 0.40

            meta_boosts[idx] = boost

        # Reciprocal Rank Fusion (RRF) over BM25 & TF-IDF ranks + metadata boost
        bm25_order = sorted(range(self.num_docs), key=lambda i: bm25_scores[i], reverse=True)
        tfidf_order = sorted(range(self.num_docs), key=lambda i: tfidf_scores[i], reverse=True)

        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        tfidf_rank = {idx: rank + 1 for rank, idx in enumerate(tfidf_order)}

        rrf_k = 60.0
        max_bm25 = max(bm25_scores) or 1.0
        scored: list[tuple[int, float]] = []
        for idx in range(self.num_docs):
            # Only consider chunks that have at least some lexical or metadata match
            if bm25_scores[idx] <= 0.0 and tfidf_scores[idx] <= 0.0 and meta_boosts[idx] <= 0.0:
                continue
            rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + tfidf_rank[idx]))
            # Scale RRF into a readable score and blend normalized BM25 + metadata boost
            combined = (rrf * 30.0) + (0.4 * (bm25_scores[idx] / max_bm25)) + meta_boosts[idx]
            scored.append((idx, combined))

        scored.sort(key=lambda item: item[1], reverse=True)
        results: list[RetrievedChunk] = []
        for idx, total_score in scored[:top_k]:
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=round(total_score, 4),
                    bm25_score=round(bm25_scores[idx], 4),
                    tfidf_score=round(tfidf_scores[idx], 4),
                    metadata_boost=round(meta_boosts[idx], 4),
                )
            )
        return results
