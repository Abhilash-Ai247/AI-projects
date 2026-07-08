"""Streamlit chat UI for the PostgreSQL 16 RAG Q&A app (requirement #8).
 
Run:  streamlit run app.py
"""
from __future__ import annotations
 
import streamlit as st
 
from rag_app.config import CONFIG
from rag_app.rag_pipeline import RAGPipeline, sources_block
 
st.set_page_config(page_title="PostgreSQL 16 Q&A", page_icon="🐘", layout="centered")
 
 
@st.cache_resource(show_spinner="Loading models and index...")
def get_pipeline() -> RAGPipeline:
    """Built once per server process and shared across sessions/users."""
    return RAGPipeline()
 
 
st.title("🐘 PostgreSQL 16 Q&A")
st.caption(
    f"Retrieval-Augmented Q&A over the PostgreSQL 16 docs · "
    f"embeddings: `{CONFIG.embedding_model}` · LLM: `{CONFIG.groq_model}`"
)
 
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-k passages", 1, 10, CONFIG.top_k)
    st.markdown(
        "**Guardrail:** off-topic questions (below the relevance threshold) are "
        "declined instead of answered."
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()
 
if "messages" not in st.session_state:
    st.session_state.messages = []
 
# Replay history.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                st.markdown(msg["sources"])
 
try:
    pipeline = get_pipeline()
except Exception as e:  # index missing or GROQ key absent
    st.error(f"Startup error: {e}")
    st.stop()
 
if prompt := st.chat_input("Ask about PostgreSQL 16 (SELECT, indexes, MVCC, ...)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
 
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            # Pass prior turns (req #4), excluding the message just added.
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            resp = pipeline.answer(prompt, history=history, top_k=top_k)
 
        st.markdown(resp.answer)
        sources_md = ""
        if resp.used_context and resp.hits:
            sources_md = sources_block(resp.hits)
            with st.expander("Sources"):
                st.markdown(sources_md)
 
    st.session_state.messages.append(
        {"role": "assistant", "content": resp.answer, "sources": sources_md}
    )