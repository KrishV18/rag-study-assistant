import re
import numpy as np
from rank_bm25 import BM25Okapi

import store

TOKEN_RE = re.compile(r"[a-z0-9]+")
_INDEX_CACHE: dict[tuple[str, str], "HybridIndex"] = {}


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens for BM25."""
    return TOKEN_RE.findall(text.lower())


class HybridIndex:
    """In-memory dense + BM25 hybrid index with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, collection_name: str) -> None:
        self.collection_name = collection_name
        client = store._get_client()
        collection = client.get_collection(name=collection_name, embedding_function=None)
        raw = collection.get(include=["documents", "metadatas", "embeddings"])

        self.ids: list[str] = list(raw.get("ids") or [])
        self.documents: list[str] = list(raw.get("documents") or [])
        self.metadatas: list[dict] = list(raw.get("metadatas") or [])
        raw_embeddings = raw.get("embeddings")
        if self.ids and raw_embeddings is not None and len(raw_embeddings) > 0:
            self.embeddings = np.asarray(raw_embeddings, dtype=np.float32)
        else:
            self.embeddings = np.empty((0, 0), dtype=np.float32)

        if self.documents:
            tokenized = [_tokenize(doc) for doc in self.documents]
            # BM25Okapi requires at least one non-empty token list to avoid zero avgdl edge cases.
            self.bm25 = BM25Okapi(tokenized) if any(tokenized) else None
        else:
            self.bm25 = None

    def search(
        self,
        query: str,
        k: int = 10,
        pool: int = 30,
        rrf_k: int = 60,
    ) -> tuple[list[dict], float]:
        """Search via dense cosine + BM25 fused with RRF.

        Returns:
            (top_k_results, top_dense) where each result dict has keys
            {"id", "text", "file", "page", "type", "score", "rrf", "bm25"}
            with `score` holding the chunk's dense cosine similarity, and
            `top_dense` is the maximum dense cosine across the entire collection.
        """
        if not self.ids or self.embeddings.size == 0:
            return [], 0.0

        model = store._get_model()
        prefixed_query = f"{store.QUERY_PREFIX}{query}"
        q_vec = model.encode([prefixed_query], normalize_embeddings=True)[0].astype(np.float32)

        dense_scores = self.embeddings @ q_vec
        top_dense = float(np.max(dense_scores))
        if k <= 0:
            return [], top_dense

        dense_order = np.argsort(-dense_scores, kind="mergesort")[:pool]

        if self.bm25 is not None:
            q_tokens = _tokenize(query)
            bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
            positive_mask = bm25_scores > 0
            if np.any(positive_mask):
                bm25_sorted = np.argsort(-bm25_scores, kind="mergesort")
                bm25_order = [int(i) for i in bm25_sorted if positive_mask[i]][:pool]
            else:
                bm25_order = []
        else:
            bm25_scores = np.zeros(len(self.ids), dtype=np.float64)
            bm25_order = []

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_order, start=1):
            idx_int = int(idx)
            rrf_scores[idx_int] = rrf_scores.get(idx_int, 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx_int in enumerate(bm25_order, start=1):
            rrf_scores[idx_int] = rrf_scores.get(idx_int, 0.0) + 1.0 / (rrf_k + rank)

        ranked_indices = sorted(
            rrf_scores.keys(),
            key=lambda idx_int: (-rrf_scores[idx_int], -float(dense_scores[idx_int])),
        )[:k]

        results = []
        for idx_int in ranked_indices:
            meta = self.metadatas[idx_int]
            results.append(
                {
                    "id": self.ids[idx_int],
                    "text": self.documents[idx_int],
                    "file": meta["file"],
                    "page": meta["page"],
                    "type": meta["type"],
                    "score": float(dense_scores[idx_int]),
                    "rrf": float(rrf_scores[idx_int]),
                    "bm25": float(bm25_scores[idx_int]),
                }
            )
        return results, top_dense


def get_hybrid_index(collection_name: str) -> HybridIndex:
    """Return a cached HybridIndex for the given collection (keyed by Chroma path + name)."""
    cache_key = (str(store.CHROMA_PATH), collection_name)
    if cache_key not in _INDEX_CACHE:
        _INDEX_CACHE[cache_key] = HybridIndex(collection_name)
    return _INDEX_CACHE[cache_key]

