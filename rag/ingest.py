
import argparse
from pathlib import Path
from .splitter import load_pdf, chunk_text
from .embed import embed_texts
from .index import FaissStore

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", required=True)
parser.add_argument("--index_dir", required=True)
parser.add_argument("--chunk_size", type=int, default=800)
parser.add_argument("--overlap", type=int, default=120)

def main():
    args = parser.parse_args()
    pdf_dir = Path(args.input_dir)
    texts, meta = [], []

    for pdf in pdf_dir.glob("*.pdf"):
        pages = load_pdf(str(pdf))
        for p in pages:
            for ch in chunk_text(p["text"], args.chunk_size, args.overlap):
                texts.append(ch)
                meta.append({"page": p["page"], "path": str(pdf)})

    print(f"Loaded {len(texts)} chunks from {pdf_dir}")
    embs = embed_texts(texts)

    store = FaissStore(embs.shape[1], args.index_dir)
    store.add(embs.astype("float32"), texts, meta)
    store.save()
    print(f"Index saved to {args.index_dir}")

if __name__ == "__main__":
    main()
