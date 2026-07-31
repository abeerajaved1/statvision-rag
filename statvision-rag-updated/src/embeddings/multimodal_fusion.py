"""Multimodal embedding: fuses text and image embeddings into a unified space."""
import logging
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

from src.config import Config
from src.embeddings.text_embedder import TextEmbedder
from src.embeddings.image_embedder import ImageEmbedder

logger = logging.getLogger(__name__)


class MultimodalFusion:
    """Fuses text and image embeddings into unified multimodal vectors."""

    def __init__(
        self,
        text_embedder: TextEmbedder = None,
        image_embedder: ImageEmbedder = None
    ):
        self.text_embedder = text_embedder or TextEmbedder()
        self.image_embedder = image_embedder or ImageEmbedder()
        self._target_dim = None  # Will be set after first embedding

    def _pad_or_truncate(self, embedding: np.ndarray, target_dim: int) -> np.ndarray:
        """Pad or truncate embedding to match target dimension."""
        current_dim = embedding.shape[0]
        
        if current_dim == target_dim:
            return embedding
        
        if current_dim < target_dim:
            # Pad with zeros
            padding = np.zeros(target_dim - current_dim, dtype=np.float32)
            return np.concatenate([embedding, padding])
        else:
            # Truncate
            return embedding[:target_dim]

    def embed_batch(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Embed a batch of documents. Returns docs with 'embedding' as numpy arrays."""
        if not documents:
            return []

        # Separate text docs from image docs
        text_docs = []
        text_indices = []
        image_docs = []
        image_indices = []

        for idx, doc in enumerate(documents):
            modality = doc.get("modality", "text")
            if modality in ("graph_description", "image_description"):
                image_docs.append(doc)
                image_indices.append(idx)
            else:
                text_docs.append(doc)
                text_indices.append(idx)

        logger.info("Embedding batch: %d text, %d image", len(text_docs), len(image_docs))

        # ========== EMBED TEXT ==========
        text_embeddings = []
        if text_docs:
            texts = [d.get("text", "") for d in text_docs]
            try:
                raw_embeddings = self.text_embedder.embed(texts)
                for emb in raw_embeddings:
                    if isinstance(emb, np.ndarray):
                        text_embeddings.append(emb.astype(np.float32))
                    elif isinstance(emb, list):
                        text_embeddings.append(np.array(emb, dtype=np.float32))
                    else:
                        text_embeddings.append(np.array(emb, dtype=np.float32))
                logger.info("Text embeddings: %d vectors, dim=%s", 
                           len(text_embeddings),
                           text_embeddings[0].shape if text_embeddings else "N/A")
            except Exception as e:
                logger.error("Text embedding failed: %s", e)
                raise

        # ========== EMBED IMAGES ==========
        image_embeddings = []
        if image_docs:
            image_paths = [d.get("image_path", "") for d in image_docs]
            valid_paths = [p for p in image_paths if p and Path(p).exists()]
            
            if valid_paths:
                try:
                    if hasattr(self.image_embedder, 'embed_batch'):
                        raw_embeddings = self.image_embedder.embed_batch(valid_paths)
                    else:
                        raw_embeddings = [self.image_embedder.embed(p) for p in valid_paths]
                    
                    for emb in raw_embeddings:
                        if isinstance(emb, np.ndarray):
                            image_embeddings.append(emb.astype(np.float32))
                        elif isinstance(emb, list):
                            image_embeddings.append(np.array(emb, dtype=np.float32))
                        else:
                            image_embeddings.append(np.array(emb, dtype=np.float32))
                    logger.info("Image embeddings: %d vectors, dim=%s",
                               len(image_embeddings),
                               image_embeddings[0].shape if image_embeddings else "N/A")
                except Exception as e:
                    logger.error("Image embedding failed: %s", e)
                    for _ in image_docs:
                        image_embeddings.append(np.zeros(512, dtype=np.float32))

        # ========== UNIFY DIMENSIONS ==========
        # Determine target dimension (use the larger one, or first available)
        all_dims = []
        if text_embeddings:
            all_dims.append(text_embeddings[0].shape[0])
        if image_embeddings:
            all_dims.append(image_embeddings[0].shape[0])
        
        if not all_dims:
            logger.error("No embeddings generated!")
            return documents

        target_dim = max(all_dims)  # Use largest dimension
        logger.info("Unifying all embeddings to dimension: %d", target_dim)

        # Pad/truncate text embeddings
        for i in range(len(text_embeddings)):
            text_embeddings[i] = self._pad_or_truncate(text_embeddings[i], target_dim)

        # Pad/truncate image embeddings
        for i in range(len(image_embeddings)):
            image_embeddings[i] = self._pad_or_truncate(image_embeddings[i], target_dim)

        # ========== COMBINE BACK INTO DOCUMENTS ==========
        for i, idx in enumerate(text_indices):
            documents[idx]["embedding"] = text_embeddings[i]

        for i, idx in enumerate(image_indices):
            if i < len(image_embeddings):
                documents[idx]["embedding"] = image_embeddings[i]
            else:
                documents[idx]["embedding"] = np.zeros(target_dim, dtype=np.float32)

        # ========== FINAL SAFETY CHECK ==========
        for doc in documents:
            emb = doc.get("embedding")
            if emb is None:
                logger.warning("Missing embedding, using zero vector")
                doc["embedding"] = np.zeros(target_dim, dtype=np.float32)
            elif isinstance(emb, list):
                doc["embedding"] = np.array(emb, dtype=np.float32)
            elif isinstance(emb, np.ndarray):
                doc["embedding"] = emb.astype(np.float32)
                # Double-check dimension
                if doc["embedding"].shape[0] != target_dim:
                    doc["embedding"] = self._pad_or_truncate(doc["embedding"], target_dim)
            else:
                doc["embedding"] = np.array(emb, dtype=np.float32)

        logger.info("Successfully embedded %d documents (all dim=%d)", 
                   len(documents), target_dim)
        return documents