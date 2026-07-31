"""Unit tests for retrieval components."""
import pytest
from src.retrieval.vector_store import VectorStore
from src.retrieval.reranker import Reranker
from src.config import Config


class TestVectorStore:
    def test_collection_creation(self):
        vs = VectorStore()
        assert vs.collection is not None
        assert vs.collection_name == Config.VECTOR_DB_COLLECTION

    def test_add_and_search(self):
        vs = VectorStore()
        docs = [
            {
                "id": "test_1",
                "text": "GDP growth in 2024 was 3.5%",
                "embedding": [0.1] * 768,
                "metadata": {"source": "test.pdf", "page_num": 1, "modality": "text"}
            }
        ]
        vs.add_documents(docs)
        assert vs.count() >= 1

        results = vs.search([0.1] * 768, top_k=5, threshold=0.0)
        assert isinstance(results, list)

    def test_count_returns_int(self):
        vs = VectorStore()
        count = vs.count()
        assert isinstance(count, int)
        assert count >= 0


class TestReranker:
    def test_rerank_empty(self):
        reranker = Reranker()
        result = reranker.rerank("query", [])
        assert result == []
