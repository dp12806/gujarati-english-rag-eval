"""Build the search indexes once (embedding is the slow part; run on Colab GPU if needed).

    python -m src.index

Vector index: bge-m3 embeddings saved as a numpy array (simple, fast enough for
thousands of chunks; swap to ChromaDB/FAISS later if you want).
Keyword index: BM25 over simple word tokens (works for Gujarati: words are space-separated).
"""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TOKEN_RE = re.compile(r"[\w઀-૿]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def load_embedder(name: str):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name)
    return lambda texts: model.encode(texts, batch_size=16, normalize_embeddings=True,
                                      show_progress_bar=len(texts) > 50)


def build_indexes(chunks: pd.DataFrame, embed, index_dir: Path):
    from rank_bm25 import BM25Okapi
    index_dir.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(embed(chunks["text"].tolist()), dtype=np.float32)
    np.save(index_dir / "vectors.npy", vectors)
    bm25 = BM25Okapi([tokenize(t) for t in chunks["text"]])
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    return vectors, bm25


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    chunks = pd.read_parquet(cfg["data"]["chunks_path"])
    build_indexes(chunks, load_embedder(cfg["models"]["embedder"]), Path(cfg["data"]["index_dir"]))
    print(f"Indexed {len(chunks)} chunks -> {cfg['data']['index_dir']}/")


if __name__ == "__main__":
    main()
