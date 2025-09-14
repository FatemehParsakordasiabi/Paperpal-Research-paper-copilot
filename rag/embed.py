
import os
from sentence_transformers import SentenceTransformer

_model = None

def get_embedder():
    global _model
    if _model is None:
        name = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-MiniLM-L6-v2")
        _model = SentenceTransformer(name)
    return _model

def embed_texts(texts):
    model = get_embedder()
    return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
