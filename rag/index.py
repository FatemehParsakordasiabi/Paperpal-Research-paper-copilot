
import faiss
import numpy as np
import json
from pathlib import Path

class FaissStore:
    def __init__(self, dim: int, index_dir: str):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index = faiss.IndexFlatIP(dim)
        self.texts = []
        self.meta = []

    def add(self, embeddings: np.ndarray, texts, meta):
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.texts.extend(texts)
        self.meta.extend(meta)

    def save(self):
        faiss.write_index(self.index, str(self.index_dir / "index.faiss"))
        with open(self.index_dir / "store.json", "w", encoding="utf-8") as f:
            json.dump({"texts": self.texts, "meta": self.meta}, f)

    @classmethod
    def load(cls, index_dir: str):
        index = faiss.read_index(str(Path(index_dir) / "index.faiss"))
        with open(Path(index_dir) / "store.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        store = cls(index.d, index_dir)
        store.index = index
        store.texts = data["texts"]
        store.meta = data["meta"]
        return store

    def search(self, query_emb: np.ndarray, k: int = 5):
        faiss.normalize_L2(query_emb)
        D, I = self.index.search(query_emb, k)
        results = []
        for idxs, ds in zip(I, D):
            items = []
            for i, score in zip(idxs, ds):
                if i == -1:
                    continue
                items.append({"text": self.texts[i], "meta": self.meta[i], "score": float(score)})
            results.append(items)
        return results
