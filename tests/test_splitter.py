
from rag.splitter import chunk_text

def test_chunking_reasonable():
    text = " ".join(["word"] * 2000)
    chunks = chunk_text(text, 100, 20)
    assert len(chunks) > 10
    assert all(len(c.split()) <= 100 for c in chunks)
