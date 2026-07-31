"""Cross-encoder reranker for refining retrieval results."""
import logging
from typing import List, Dict

from sentence_transformers import CrossEncoder

from src.config import Config

logger = logging.getLogger(__name__)


class Reranker:
    """Reranks retrieved documents using a cross-encoder."""

    DEFAULT_MODEL = "BAAI/bge-reranker-base"

    def __init__(self, model_name: str = None):
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model = None

    def _load(self):
        if self._model is None:
            logger.info("Loading reranker: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, documents: List[Dict], top_k: int = None) -> List[Dict]:
        """Rerank documents by relevance to query."""
        top_k = top_k or Config.TOP_K_RERANK
        if not documents:
            return []

        model = self._load()
        pairs = [(query, doc.get("text", "")) for doc in documents]
        scores = model.predict(pairs)

        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)

        documents.sort(key=lambda x: x["rerank_score"], reverse=True)
        return documents[:top_k]
