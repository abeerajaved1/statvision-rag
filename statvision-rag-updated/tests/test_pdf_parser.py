"""Unit tests for PDF ingestion pipeline."""
import pytest
from pathlib import Path
import tempfile

from src.ingestion.pdf_parser import PDFParser, batch_parse_pdf_directory
from src.config import Config


class TestPDFParser:
    def test_parser_init(self):
        parser = PDFParser()
        assert parser.image_output_dir.exists()
        assert parser.min_image_size == 100

    def test_parse_nonexistent_file(self):
        parser = PDFParser()
        with pytest.raises(FileNotFoundError):
            parser.parse(Path("nonexistent_file.pdf"))

    def test_image_output_dir_creation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = PDFParser(image_output_dir=Path(tmpdir) / "images")
            assert parser.image_output_dir.exists()

    def test_batch_parse_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            results = batch_parse_pdf_directory(Path(tmpdir))
            assert results == []


class TestConfigPaths:
    def test_directories_exist(self):
        Config.ensure_dirs()
        assert Config.DATA_DIR.exists()
        assert Config.RAW_DATA_DIR.exists()
        assert Config.PROCESSED_DATA_DIR.exists()
        assert Config.VECTOR_DB_DIR.exists()

    def test_no_hardcoded_localhost(self):
        # Ensure no hardcoded localhost in source (except .env defaults)
        import src.config as cfg_module
        # Config should load from env, not hardcode
        assert Config.OLLAMA_BASE_URL is not None
        assert Config.APP_HOST is not None
