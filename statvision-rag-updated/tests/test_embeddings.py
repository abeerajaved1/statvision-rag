"""Unit tests for embedding modules."""
import pytest
import numpy as np
from src.embeddings.text_embedder import TextEmbedder
from src.config import Config


class TestTextEmbedder:
    def test_embed_single_text(self):
        embedder = TextEmbedder()
        vec = embedder.embed("Hello world")
        assert isinstance(vec, np.ndarray)
        assert vec.shape[0] == 1  # Single text = 1 vector

    def test_embed_multiple_texts(self):
        embedder = TextEmbedder()
        texts = ["Hello", "World", "Test"]
        vec = embedder.embed(texts)
        assert vec.shape[0] == 3

    def test_embed_documents(self):
        embedder = TextEmbedder()
        docs = [
            {"text": "First document", "id": "1"},
            {"text": "Second document", "id": "2"},
            {"text": "", "id": "3"}  # Empty text
        ]
        result = embedder.embed_documents(docs)
        assert "embedding" in result[0]
        assert "embedding" in result[1]
        assert "embedding" not in result[2]  # Empty text skipped
