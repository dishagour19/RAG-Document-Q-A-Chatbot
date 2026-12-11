# streamlit run app.py
import streamlit as st

import config
from src.ingest import build_index, find_files
from src.rag_chain import RAGPipeline

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")
st.title("📄 RAG Document Q&A Chatbot")
st.caption("LangChain · FAISS · HuggingFace embeddings · Llama 3 (via Ollama)")

# ---------- Sidebar: upload + index ----------
with st.sidebar:
    st.header("1. Add documents")
    uploads = st.file_uploader(
        "Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Build index", type="primary"):
        config.DATA_DIR.mkdir(exist_ok=True)
        for f in uploads or []:
            (config.DATA_DIR / f.name).write_bytes(f.getbuffer())
        with st.spinner("Reading, chunking and embedding documents..."):
            try:
                n = build_index()
                st.session_state.pop("rag", None)  # reload fresh index
                st.success(f"Indexed {n} chunks from {len(find_files())} file(s).")
            except Exception as e:
                st.error(str(e))

    st.header("2. Settings")
    st.write(f"**LLM:** `{config.LLM_MODEL}`")
    st.write(f"**Embeddings:** `{config.EMBEDDING_MODEL.split('/')[-1]}`")
    st.write(f"**Top-K chunks:** {config.TOP_K}")
    if st.button("Clear chat"):
        st.session_state.messages = []

# ---------- Load pipeline ----------
if "rag" not in st.session_state:
    try:
        st.session_state.rag = RAGPipeline()
    except FileNotFoundError:
        st.session_state.rag = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.session_state.rag is None:
    st.info("Upload documents in the sidebar and click **Build index** to start.")
    st.stop()

# ---------- Chat ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(s)

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        tokens, docs = st.session_state.rag.stream(question)
        answer = st.write_stream(tokens)
        sources = [
            f"**{d.metadata.get('source')}** (page {d.metadata.get('page', '-')}): "
            f"{d.page_content[:300].strip()}..."
            for d in docs
        ]
        with st.expander("Sources"):
            for s in sources:
                st.markdown(s)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
