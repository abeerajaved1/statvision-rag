"""Hybrid search combining dense vector + sparse keyword search."""
import logging
from typing import List, Dict
from collections import defaultdict

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import Config
from src.retrieval.vector_store import VectorStore
from src.embeddings.text_embedder import TextEmbedder

logger = logging.getLogger(__name__)


class HybridSearch:
    """Dense + sparse hybrid retrieval with alpha blending."""

    def __init__(self, vector_store: VectorStore = None, alpha: float = None):
        self.vector_store = vector_store or VectorStore()
        self.alpha = alpha if alpha is not None else Config.HYBRID_SEARCH_ALPHA
        self.text_embedder = TextEmbedder()
        self.bm25 = None
        self.corpus = []
        self.corpus_ids = []

    def build_sparse_index(self, documents: List[Dict]):
        """Build BM25 index over document texts."""
        self.corpus = [d.get("text", "").lower().split() for d in documents]
        self.corpus_ids = [d.get("id", f"doc_{i}") for i, d in enumerate(documents)]
        self.bm25 = BM25Okapi(self.corpus)
        logger.info("Built BM25 sparse index over %d documents", len(documents))

    def search(self, query: str, top_k: int = None) -> List[Dict]:
        """Hybrid search: alpha * dense_score + (1-alpha) * sparse_score."""
        top_k = top_k or Config.TOP_K_RETRIEVE

        # Dense search
        query_embedding = self.text_embedder.embed(query).tolist()[0]
        dense_results = self.vector_store.search(query_embedding, top_k=top_k * 2)
        dense_scores = {r["id"]: r["similarity"] for r in dense_results}

        # Sparse search
        sparse_scores = {}
        if self.bm25:
            tokenized_query = query.lower().split()
            bm25_scores = self.bm25.get_scores(tokenized_query)
            max_score = max(bm25_scores) if max(bm25_scores) > 0 else 1
            for idx, doc_id in enumerate(self.corpus_ids):
                sparse_scores[doc_id] = bm25_scores[idx] / max_score

        # Fuse scores
        all_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
        fused = []
        for doc_id in all_ids:
            d_score = dense_scores.get(doc_id, 0.0)
            s_score = sparse_scores.get(doc_id, 0.0)
            final = self.alpha * d_score + (1 - self.alpha) * s_score
            fused.append({"id": doc_id, "score": final})

        fused.sort(key=lambda x: x["score"], reverse=True)
        return fused[:top_k]
