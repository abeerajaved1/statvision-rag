"""Text embedding wrapper using sentence-transformers."""
import logging
from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import Config

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Produces dense text embeddings."""

    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        batch_size: int = None,
        trust_remote_code: bool = None
    ):
        self.model_name = model_name or Config.TEXT_EMBED_MODEL
        self.device = device or Config.TEXT_EMBED_DEVICE
        self.batch_size = batch_size or Config.TEXT_EMBED_BATCH_SIZE
        self.trust_remote_code = trust_remote_code if trust_remote_code is not None else Config.TEXT_EMBED_TRUST_REMOTE_CODE
        self._model = None

    def _load(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading text embedder: %s", self.model_name)
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=self.trust_remote_code
            )
        return self._model

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Embed text(s) into vectors."""
        if isinstance(texts, str):
            texts = [texts]
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return vectors

    def embed_documents(self, documents: List[dict]) -> List[dict]:
        """Embed a list of document dicts, adding 'embedding' key."""
        texts = [d["text"] for d in documents if d.get("text")]
        if not texts:
            return documents
        vectors = self.embed(texts)
        idx = 0
        for doc in documents:
            if doc.get("text"):
                doc["embedding"] = vectors[idx].tolist()
                idx += 1
        return documents
