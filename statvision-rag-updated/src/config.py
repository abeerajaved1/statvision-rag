"""Central configuration loader. No hardcoded values."""
import os
import logging
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv

# Load .env from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)


class Config:
    """All settings loaded from environment variables."""

    # Paths - all resolved to absolute paths
    PROJECT_ROOT: Path = Path(os.getenv("PROJECT_ROOT", str(PROJECT_ROOT))).resolve()
    DATA_DIR: Path = (PROJECT_ROOT / os.getenv("DATA_DIR", "data")).resolve()
    RAW_DATA_DIR: Path = (PROJECT_ROOT / os.getenv("RAW_DATA_DIR", "data/raw")).resolve()
    PROCESSED_DATA_DIR: Path = (PROJECT_ROOT / os.getenv("PROCESSED_DATA_DIR", "data/processed")).resolve()
    VECTOR_DB_DIR: Path = (PROJECT_ROOT / os.getenv("VECTOR_DB_DIR", "data/vector_db")).resolve()
    VECTOR_DB_PERSIST_DIR: Path = (PROJECT_ROOT / os.getenv("VECTOR_DB_PERSIST_DIR", "data/vector_db")).resolve()

    # Vector DB
    VECTOR_DB_PROVIDER: str = os.getenv("VECTOR_DB_PROVIDER", "chromadb")
    VECTOR_DB_COLLECTION: str = os.getenv("VECTOR_DB_COLLECTION", "statistical_knowledge")
    VECTOR_DB_HOST: str = os.getenv("VECTOR_DB_HOST", "localhost")
    VECTOR_DB_PORT: int = int(os.getenv("VECTOR_DB_PORT", "8000"))

    # Embeddings
    TEXT_EMBED_MODEL: str = os.getenv("TEXT_EMBED_MODEL", "BAAI/bge-m3")
    TEXT_EMBED_DEVICE: str = os.getenv("TEXT_EMBED_DEVICE", "cpu")
    TEXT_EMBED_BATCH_SIZE: int = int(os.getenv("TEXT_EMBED_BATCH_SIZE", "32"))
    TEXT_EMBED_TRUST_REMOTE_CODE: bool = os.getenv("TEXT_EMBED_TRUST_REMOTE_CODE", "true").lower() == "true"

    IMAGE_EMBED_MODEL: str = os.getenv("IMAGE_EMBED_MODEL", "openai/clip-vit-base-patch32")
    IMAGE_EMBED_DEVICE: str = os.getenv("IMAGE_EMBED_DEVICE", "cpu")

    # Audio / Video
    WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "base")
    WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "cpu")
    AUDIO_CHUNK_DURATION: int = int(os.getenv("AUDIO_CHUNK_DURATION", "30"))

    # LLM / Ollama
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_TEXT_MODEL: str = os.getenv("OLLAMA_TEXT_MODEL", "llama3.2")
    OLLAMA_VISION_MODEL: str = os.getenv("OLLAMA_VISION_MODEL", "llava")
    OLLAMA_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))
    OLLAMA_MAX_TOKENS: int = int(os.getenv("OLLAMA_MAX_TOKENS", "2048"))
    OLLAMA_TIMEOUT: int = int(os.getenv("OLLAMA_TIMEOUT", "120"))

    # RAG / Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    TOP_K_RETRIEVE: int = int(os.getenv("TOP_K_RETRIEVE", "5"))
    TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "3"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.70"))
    HYBRID_SEARCH_ALPHA: float = float(os.getenv("HYBRID_SEARCH_ALPHA", "0.5"))

    # Security
    ENABLE_PROMPT_GUARD: bool = os.getenv("ENABLE_PROMPT_GUARD", "true").lower() == "true"
    MAX_INPUT_LENGTH: int = int(os.getenv("MAX_INPUT_LENGTH", "4000"))
    BLOCKED_KEYWORDS: List[str] = [k.strip() for k in os.getenv("BLOCKED_KEYWORDS", "").split(",") if k.strip()]

    # App / Deployment
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT: int = int(os.getenv("APP_PORT", "8501"))
    APP_TITLE: str = os.getenv("APP_TITLE", "StatVision RAG")
    APP_ICON: str = os.getenv("APP_ICON", "📊")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # HuggingFace
    HF_TOKEN: Optional[str] = os.getenv("HF_TOKEN") or None
    HF_CACHE_DIR: Path = (PROJECT_ROOT / os.getenv("HF_CACHE_DIR", "data/hf_cache")).resolve()

    @classmethod
    def ensure_dirs(cls) -> None:
        """Create all necessary directories."""
        dirs = [
            cls.DATA_DIR, cls.RAW_DATA_DIR, cls.PROCESSED_DATA_DIR,
            cls.VECTOR_DB_DIR, cls.VECTOR_DB_PERSIST_DIR, cls.HF_CACHE_DIR
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            logger.debug("Ensured directory: %s", d)

    @classmethod
    def log_summary(cls) -> None:
        """Log configuration summary (safe, no secrets)."""
        logger.info("=== StatVision-RAG Configuration ===")
        logger.info("Project Root: %s", cls.PROJECT_ROOT)
        logger.info("Raw Data Dir: %s", cls.RAW_DATA_DIR)
        logger.info("Vector DB: %s | Collection: %s", cls.VECTOR_DB_PROVIDER, cls.VECTOR_DB_COLLECTION)
        logger.info("Text Embedder: %s", cls.TEXT_EMBED_MODEL)
        logger.info("Image Embedder: %s", cls.IMAGE_EMBED_MODEL)
        logger.info("LLM Text: %s | Vision: %s", cls.OLLAMA_TEXT_MODEL, cls.OLLAMA_VISION_MODEL)
        logger.info("RAG Top-K: %d retrieve / %d rerank", cls.TOP_K_RETRIEVE, cls.TOP_K_RERANK)
        logger.info("=====================================")


# Initialize
Config.ensure_dirs()
Config.log_summary()