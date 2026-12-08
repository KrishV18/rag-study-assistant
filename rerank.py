from sentence_transformers import CrossEncoder
import torch

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 512
BATCH_SIZE = 16


class Reranker:
    """Lazily loaded singleton CrossEncoder reranker (caches per model and max_length)."""

    _instance: "Reranker | None" = None

    def __new__(cls) -> "Reranker":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._models = {}
        return cls._instance

    def _get_model(
        self,
        model_name: str = MODEL_NAME,
        max_length: int = MAX_LENGTH,
    ) -> CrossEncoder:
        """Load the CrossEncoder model once per (model_name, max_length) on CUDA if available."""
        key = (model_name, int(max_length))
        if key == (MODEL_NAME, MAX_LENGTH) and self._model is not None:
            return self._model
        if key not in self._models:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = CrossEncoder(model_name, max_length=int(max_length), device=device)
            self._models[key] = model
            if key == (MODEL_NAME, MAX_LENGTH):
                self._model = model
        return self._models[key]

    def rerank(
        self,
        query: str,
        hits: list[dict],
        top_k: int = 10,
        model_name: str = MODEL_NAME,
        max_length: int = MAX_LENGTH,
    ) -> list[dict]:
        """Score (query, hit['text']) pairs in batches of 16 and return top_k sorted by raw score."""
        if not hits or top_k <= 0:
            return []

        model = self._get_model(model_name=model_name, max_length=max_length)
        pairs = [(query, hit["text"]) for hit in hits]
        scores = model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)

        scored_hits = [
            {**hit, "rerank": float(score)}
            for hit, score in zip(hits, scores)
        ]
        scored_hits.sort(key=lambda h: h["rerank"], reverse=True)
        return scored_hits[:top_k]


def rerank(
    query: str,
    hits: list[dict],
    top_k: int = 10,
    model_name: str = MODEL_NAME,
    max_length: int = MAX_LENGTH,
) -> list[dict]:
    """Convenience wrapper using the lazily loaded Reranker singleton."""
    return Reranker().rerank(
        query,
        hits,
        top_k=top_k,
        model_name=model_name,
        max_length=max_length,
    )

