"""Streamlit demo:  streamlit run app.py   (needs papers/ downloaded + GPU for Gemma, or tick 'retrieval only')"""
import sys; sys.path.insert(0, "src")
import streamlit as st
from ingest import load_or_build
from retrieval import Retriever

st.title("Research Paper Q&A")
mode = st.sidebar.selectbox("Retrieval", ["hybrid", "bm25", "dense"])
rerank = st.sidebar.checkbox("Reranker", True)
only_ret = st.sidebar.checkbox("Retrieval only (no LLM)", True)

@st.cache_resource
def get_retriever(mode, rerank):
    return Retriever(load_or_build(200), mode, rerank)

@st.cache_resource
def get_gen():
    from generate import Generator
    return Generator()

q = st.text_input("Ask about LoRA, QLoRA, RAG, ...")
if q:
    ps = get_retriever(mode, rerank).search(q, k=5)
    if not only_ret:
        st.write(get_gen().answer(q, ps))
    for i, p in enumerate(ps, 1):
        with st.expander(f"[{i}] {p['paper']} p.{p['page']}"):
            st.write(p["text"])
