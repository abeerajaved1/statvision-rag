"""ChromaDB vector store manager."""
import logging
from pathlib import Path
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings

from src.config import Config

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages persistent storage and retrieval of multimodal vectors.
    
    Supports per-user collections for privacy isolation.
    """

    def __init__(
        self,
        collection_name: str = None,
        persist_dir: Path = None,
        host: str = None,
        port: int = None
    ):
        self.collection_name = collection_name or Config.VECTOR_DB_COLLECTION
        self.persist_dir = Path(persist_dir) if persist_dir else Config.VECTOR_DB_PERSIST_DIR
        self.host = host or Config.VECTOR_DB_HOST
        self.port = port or Config.VECTOR_DB_PORT
        self.client = None
        self.collection = None
        self._connect()

    def _connect(self):
        """Initialize ChromaDB client."""
        if Config.VECTOR_DB_PROVIDER.lower() == "chromadb":
            self.client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=Settings(anonymized_telemetry=False)
            )
        else:
            raise ValueError(f"Unsupported vector DB: {Config.VECTOR_DB_PROVIDER}")

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("Connected to collection: %s", self.collection_name)

    def add_documents(self, documents: List[Dict]) -> None:
        """Add documents with embeddings to the vector store."""
        if not documents:
            return

        ids = [d.get("id", f"doc_{i}") for i, d in enumerate(documents)]
        embeddings = [d["embedding"] for d in documents if "embedding" in d]
        texts = [d.get("text", "") for d in documents]
        metadatas = [
            {k: v for k, v in d.items() if k not in ("id", "embedding", "text")}
            for d in documents
        ]

        if not embeddings:
            logger.warning("No embeddings found in documents. Skipping add.")
            return

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        logger.info("Added %d documents to vector store", len(documents))

    def search(
        self,
        query_embedding: List[float],
        top_k: int = None,
        threshold: float = None,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """Search vectors by similarity."""
        top_k = top_k or Config.TOP_K_RETRIEVE
        threshold = threshold if threshold is not None else Config.SIMILARITY_THRESHOLD

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_dict,
            include=["documents", "metadatas", "distances"]
        )

        hits = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            similarity = 1 - distance  # cosine distance -> similarity
            if similarity >= threshold:
                hits.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "similarity": round(similarity, 4)
                })

        hits.sort(key=lambda x: x["similarity"], reverse=True)
        return hits

    def delete_collection(self):
        """Drop the entire collection."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.warning("Deleted collection: %s", self.collection_name)
        except Exception as e:
            logger.error("Failed to delete collection %s: %s", self.collection_name, e)
            raise

    def count(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 0