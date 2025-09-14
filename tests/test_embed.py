
from rag.embed import embed_texts

def test_embedding_shape():
    embs = embed_texts(["hello", "world"])
    assert embs.shape[0] == 2
    assert len(embs.shape) == 2
