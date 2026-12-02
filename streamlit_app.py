"""Streamlit web interface for the Provider-Agnostic Annual Report Knowledge Engine."""

from __future__ import annotations

import os
import streamlit as st

from app.config import Settings
from app.engine.qa_engine import AnnualReportQAEngine
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMConfigurationError, LLMProvider, LLMProviderError
from app.llm.factory import create_llm_provider
from app.llm.gemini_provider import GeminiProvider
from app.llm.openai_provider import OpenAIProvider


def _build_provider_from_ui(
    settings: Settings,
    selected_provider: str,
    pasted_api_key: str,
) -> LLMProvider:
    key = pasted_api_key.strip()
    if not key:
        return create_llm_provider(settings, provider_override=selected_provider)
    if selected_provider == "openai":
        return OpenAIProvider(api_key=key, model=settings.openai_model)
    if selected_provider == "gemini":
        return GeminiProvider(api_key=key, model=settings.gemini_model)
    if selected_provider == "anthropic":
        return AnthropicProvider(api_key=key, model=settings.anthropic_model)
    return create_llm_provider(settings, provider_override=selected_provider)


def _sync_streamlit_secrets_to_env() -> None:
    """Expose Streamlit Cloud secrets to os.environ so Settings.from_env() reads them uniformly."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str) and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass


@st.cache_resource
def _get_engine(_cache_bust: str = "v3") -> tuple[Settings, AnnualReportQAEngine]:
    _sync_streamlit_secrets_to_env()
    settings = Settings.from_env()
    return settings, AnnualReportQAEngine(settings)


def main() -> None:
    st.set_page_config(
        page_title="Annual Report Knowledge Engine",
        page_icon="📊",
        layout="wide",
    )

    settings, engine = _get_engine()

    st.title("Annual Report Knowledge Engine")
    st.caption(
        "Audit-grade Q&A · Strict Local PyMuPDF Extraction · Table-Preserving Chunking · "
        "Multi-Hop Grounded Retrieval · Provider-Agnostic LLM Adapters"
    )

    with st.sidebar:
        st.header("1. Upload Annual Report PDF")
        st.caption("Parsed strictly locally via PyMuPDF (`fitz`). Raw PDFs are never uploaded to LLM APIs.")

        uploaded = st.file_uploader("Choose corporate Annual Report (.pdf)", type=["pdf"])
        if uploaded is not None and st.button("Extract & Index PDF", type="primary", use_container_width=True):
            progress_bar = st.progress(0, text="Starting local PyMuPDF extraction...")

            def _on_progress(page_num: int, total_pages: int, section: str) -> None:
                pct = min(100, int(round((page_num / max(1, total_pages)) * 100)))
                short_sec = (section[:36] + "...") if len(section) > 39 else section
                progress_bar.progress(
                    pct,
                    text=f"Extracting page {page_num} of {total_pages} ({pct}%) · {short_sec}",
                )

            meta = engine.ingest_pdf_bytes(
                uploaded.name,
                uploaded.getvalue(),
                progress_callback=_on_progress,
            )
            progress_bar.progress(100, text="Extraction & indexing complete!")
            st.success(
                f"Indexed **{meta.filename}**: {meta.total_pages} pages, "
                f"{meta.total_tables} tables, {meta.total_chunks} chunks."
            )
            st.session_state["selected_doc_id"] = meta.doc_id

        st.divider()
        st.header("2. Indexed Reports")
        docs = engine.store.list_documents()
        if not docs:
            st.info("No reports indexed yet.")
            selected_doc = None
        else:
            doc_map = {d.doc_id: d for d in docs}
            doc_ids = [d.doc_id for d in docs]
            default_idx = 0
            if st.session_state.get("selected_doc_id") in doc_map:
                default_idx = doc_ids.index(st.session_state["selected_doc_id"])

            chosen_id = st.selectbox(
                "Active Annual Report",
                options=doc_ids,
                index=default_idx,
                format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].total_pages}p, {doc_map[did].total_tables} tables)",
            )
            selected_doc = doc_map[chosen_id]
            st.session_state["selected_doc_id"] = chosen_id

            with st.expander("Preview Extracted Financial Tables"):
                table_chunks = [c for c in engine.store.load_chunks(chosen_id) if c.contains_table]
                if not table_chunks:
                    st.caption("No tables detected in this PDF.")
                else:
                    for tc in table_chunks[:15]:
                        st.markdown(f"**Page {tc.primary_page}** — `{tc.section_header}`")
                        st.markdown(tc.content)
                        st.divider()

    # Main query area
    providers_info = settings.configured_providers()
    provider_names = list(providers_info.keys())
    default_p_idx = provider_names.index(settings.llm_provider) if settings.llm_provider in provider_names else 0

    st.subheader("3. Provider & Audit Query")
    col_prov, col_key = st.columns([1.1, 1.9])
    with col_prov:
        selected_provider = st.selectbox(
            "LLM Provider",
            options=provider_names,
            index=default_p_idx,
            format_func=lambda p: (
                f"{p.upper()} ({providers_info[p]['model']})"
                + ("" if providers_info[p]["configured"] else " [no env key]")
            ),
        )
    with col_key:
        pasted_api_key = st.text_input(
            f"{selected_provider.upper()} API Key (optional)",
            type="password",
            placeholder="Paste API key here, or leave blank to use .env / Streamlit Secrets",
            help="Kept only in your active browser session memory; never written to disk.",
        )

    has_pasted_key = bool(pasted_api_key and pasted_api_key.strip())
    has_env_key = bool(providers_info[selected_provider]["configured"])
    if has_pasted_key:
        st.caption(f"Key status: Using pasted {selected_provider.upper()} API key for this session.")
    elif has_env_key:
        st.caption(f"Key status: Using {selected_provider.upper()} API key from `.env` / Streamlit Secrets.")
    else:
        st.warning(f"No {selected_provider.upper()} key found in `.env` / Secrets. Paste an API key above to run queries.")

    question = st.text_area(
        "Enter your financial or governance question",
        placeholder="e.g., What is P&G's largest single customer by revenue percentage, and which Board Director previously served as that customer's CFO?",
        height=95,
    )

    has_any_key = has_pasted_key or has_env_key
    run_disabled = selected_doc is None or not question.strip() or not has_any_key
    if st.button("Run Audit Query", type="primary", disabled=run_disabled):
        assert selected_doc is not None
        with st.spinner(f"Retrieving context & querying {selected_provider.upper()}..."):
            try:
                provider = _build_provider_from_ui(settings, selected_provider, pasted_api_key)
                resp = engine.query(
                    doc_id=selected_doc.doc_id,
                    question=question,
                    llm_provider=provider,
                )
                st.session_state["last_response"] = resp
            except (LLMConfigurationError, LLMProviderError, ValueError) as exc:
                st.error(str(exc))

    resp = st.session_state.get("last_response")
    if resp is not None:
        st.divider()
        st.subheader("Audit Response")
        b1, b2 = st.columns([2, 1])
        with b1:
            st.caption(f"Provider: **{resp.provider.upper()}** · Model: `{resp.model}`")
        with b2:
            if resp.found:
                st.success("Grounded Answer")
            else:
                st.warning("Not Found in Document")

        if resp.found:
            st.markdown(resp.answer)
        else:
            st.warning(resp.answer)

        st.subheader("Source Citations & Verbatim Excerpts")
        if not resp.citations:
            st.caption("No source citations returned.")
        else:
            for cit in resp.citations:
                status_label = "Verified in Extracted Source" if cit.verified_in_source else "Check Excerpt"
                with st.container(border=True):
                    st.markdown(f"**Page {cit.page_number}** · `{cit.section}` · *{status_label}*")
                    st.markdown(cit.excerpt)

        with st.expander("Retrieved Context Chunks (Audit Trail)"):
            for item in resp.retrieved_chunks:
                c = item.chunk
                pages_str = ", ".join(str(p) for p in c.page_numbers)
                table_tag = " · Table Intact" if c.contains_table else ""
                st.markdown(
                    f"**`{c.chunk_id}`** · Page(s): {pages_str} · `{c.section_header}`{table_tag} · Score: `{item.score}`"
                )
                st.markdown(c.content)
                st.divider()


if __name__ == "__main__":
    main()
