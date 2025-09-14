
import numpy as np
from .embed import embed_texts
from .index import FaissStore

class Retriever:
    def __init__(self, index_dir: str):
        self.store = FaissStore.load(index_dir)

    def query(self, question: str, k: int = 5):
        q_emb = embed_texts([question])
        hits = self.store.search(q_emb.astype("float32"), k=k)[0]
        context = "\n\n".join([h["text"] for h in hits])
        sources = [{"page": h["meta"]["page"], "path": h["meta"]["path"]} for h in hits]
        return context, sources
