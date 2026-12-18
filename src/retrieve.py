"""Four retrieval variants to compare:

R1_vector     bge-m3 cosine similarity
R2_hybrid     vector + BM25 merged with Reciprocal Rank Fusion (RRF)
R3_translate  translate the question to English with the LLM, then R2
              (also keeps the original question's results in the fusion)
R4_rerank     R2 candidates re-scored by a cross-encoder reranker (bge-reranker-v2-m3)
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.index import tokenize


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score = sum 1/(k + rank). Robust way to merge rankings."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, chunks: pd.DataFrame, index_dir: Path, embed, translate=None,
                 rerank=None, candidates: int = 20):
        self.chunks = chunks.reset_index(drop=True)
        self.vectors = np.load(Path(index_dir) / "vectors.npy")
        with open(Path(index_dir) / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.embed, self.translate, self.rerank_fn = embed, translate, rerank
        self.n_cand = candidates

    def _vector(self, q: str) -> list[int]:
        qv = np.asarray(self.embed([q]), dtype=np.float32)[0]
        return list(np.argsort(-(self.vectors @ qv))[: self.n_cand])

    def _bm25(self, q: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(q))
        return list(np.argsort(-scores)[: self.n_cand])

    def search(self, q: str, variant: str, k: int = 5) -> pd.DataFrame:
        if variant == "R1_vector":
            idx = self._vector(q)
        elif variant == "R2_hybrid":
            idx = rrf([self._vector(q), self._bm25(q)])
        elif variant == "R3_translate":
            q_en = self.translate(q) if self.translate else q
            idx = rrf([self._vector(q_en), self._bm25(q_en), self._vector(q)])
        elif variant == "R4_rerank":
            cand = rrf([self._vector(q), self._bm25(q)])[: self.n_cand]
            scores = self.rerank_fn(q, self.chunks.loc[cand, "text"].tolist())
            idx = [cand[i] for i in np.argsort(-np.asarray(scores))]
        else:
            raise ValueError(variant)
        return self.chunks.loc[idx[:k]].assign(rank=range(1, min(k, len(idx)) + 1))


def load_reranker(name: str):
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(name)
    return lambda q, texts: model.predict([(q, t) for t in texts])
