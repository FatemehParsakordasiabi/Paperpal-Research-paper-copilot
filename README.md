
# PaperPal: Research Paper Copilot (RAG)

Chat with your PDFs (papers, reports, docs) using an end‑to‑end, production‑style Generative AI stack:

- **Ingestion → Chunking → Embeddings → Vector Index (FAISS) → Retrieval → LLM Generation**
- **Two interfaces:** Streamlit UI and FastAPI API
- **Evaluation:** RAGAS (faithfulness, answer relevancy, context precision)
- **Quality:** tests (pytest), pre-commit, Docker, Makefile, .env config

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
make ingest INPUT_DIR=data/raw/sample_papers INDEX_DIR=data/index
make app      # Streamlit at http://localhost:8501
# or
make api      # FastAPI at http://localhost:8000/docs
```
## Env
See `.env.example`.
## Makefile
`make install | format | ingest | app | api | test | eval`
## License
MIT
