"""Text chunking strategies for RAG."""
import logging
import re
from typing import List

from src.config import Config

logger = logging.getLogger(__name__)


class TextChunker:
    """Chunks text into overlapping segments for embedding."""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP

    def chunk(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        if not text or not text.strip():
            return []

        # Clean text
        text = re.sub(r"\s+", " ", text.strip())

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.chunk_size
            chunk = text[start:end]

            # Try to break at sentence boundary
            if end < text_len:
                last_period = chunk.rfind(".")
                if last_period > self.chunk_size * 0.5:
                    end = start + last_period + 1
                    chunk = text[start:end]

            chunks.append(chunk.strip())
            start = end - self.chunk_overlap

        logger.debug("Chunked %d chars into %d chunks", text_len, len(chunks))
        return chunks

    def chunk_with_metadata(self, text: str, source: str, page_num: int) -> List[dict]:
        """Chunk text and attach metadata."""
        chunks = self.chunk(text)
        return [
            {
                "text": chunk,
                "source": source,
                "page_num": page_num,
                "chunk_idx": i,
                "modality": "text"
            }
            for i, chunk in enumerate(chunks)
        ]
