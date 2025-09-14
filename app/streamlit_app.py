
import os
import streamlit as st
from dotenv import load_dotenv
from rag.retrieve import Retriever
from gen.llm import get_llm
from gen.guard import redact

load_dotenv()

st.set_page_config(page_title="PaperPal", layout="wide")
st.title("📄 PaperPal — Research Paper Copilot")

index_dir = os.getenv("INDEX_DIR", "data/index")
llm = get_llm()

if not os.path.exists(os.path.join(index_dir, "index.faiss")):
    st.warning("No index found. Run `make ingest INPUT_DIR=data/raw/sample_papers INDEX_DIR=data/index`. ")
else:
    retriever = Retriever(index_dir)

question = st.text_input("Ask a question about your papers:")

if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        context, sources = retriever.query(question, k=5)
        prompt = f"You are PaperPal. Use the context to answer.\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        answer = llm.generate(prompt)
        st.subheader("Answer")
        st.write(redact(answer))
        st.subheader("Sources")
        for s in sources:
            st.write(f"{os.path.basename(s['path'])} — page {s['page']}")

st.sidebar.header("How to use")
st.sidebar.markdown("1. Put PDFs into `data/raw/sample_papers` → 2. Run `make ingest` → 3. Ask questions here.")
