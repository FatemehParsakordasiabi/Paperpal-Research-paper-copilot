
import numpy as np
from rag.index import FaissStore

def test_index_roundtrip(tmp_path):
    store = FaissStore(3, tmp_path)
    embs = np.random.rand(5,3).astype("float32")
    texts = [f"text {i}" for i in range(5)]
    meta = [{"page": 1, "path": "x.pdf"} for _ in range(5)]
    store.add(embs, texts, meta)
    store.save()

    loaded = FaissStore.load(tmp_path)
    assert len(loaded.texts) == 5
