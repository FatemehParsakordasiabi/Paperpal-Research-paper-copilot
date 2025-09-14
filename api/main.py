
import os
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from rag.retrieve import Retriever
from gen.llm import get_llm

load_dotenv()
app = FastAPI(title="PaperPal API")

class Query(BaseModel):
    question: str

INDEX_DIR = os.getenv("INDEX_DIR", "data/index")
retriever = Retriever(INDEX_DIR)
llm = get_llm()

@app.post("/ask")
def ask(q: Query):
    context, sources = retriever.query(q.question, k=5)
    prompt = f"Use the context to answer.\nContext:\n{context}\n\nQuestion: {q.question}\nAnswer:"
    answer = llm.generate(prompt)
    return {"answer": answer, "sources": sources}
