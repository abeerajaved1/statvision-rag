"""PDF parser: extracts text, tables, and images from statistical documents."""
import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

import fitz  # PyMuPDF
from PIL import Image

from src.config import Config

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    """Represents a single parsed page."""
    page_num: int
    text: str
    tables: List[str]
    image_paths: List[str]
    metadata: Dict[str, Any]


@dataclass
class ParsedDocument:
    """Represents a fully parsed PDF."""
    source_path: str
    doc_id: str
    pages: List[ExtractedPage]
    total_pages: int


class PDFParser:
    """Extracts multimodal content from PDFs."""

    def __init__(self, image_output_dir: Path = None):
        self.image_output_dir = image_output_dir or Config.PROCESSED_DATA_DIR / "images"
        self.image_output_dir.mkdir(parents=True, exist_ok=True)
        self.min_image_size = 100

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """Parse a PDF and return structured content."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc_id = hashlib.md5(pdf_path.read_bytes()).hexdigest()[:12]
        doc = fitz.open(str(pdf_path))
        pages: List[ExtractedPage] = []

        logger.info("Parsing PDF: %s (%d pages)", pdf_path.name, len(doc))

        for page_idx in range(len(doc)):
            page = doc.load_page(page_idx)
            text = page.get_text("text")  # FIXED: Use "text" instead of "markdown"
            tables = self._extract_tables(page)
            image_paths = self._extract_images(page, doc_id, page_idx)

            pages.append(ExtractedPage(
                page_num=page_idx + 1,
                text=text,
                tables=tables,
                image_paths=image_paths,
                metadata={"width": page.rect.width, "height": page.rect.height}
            ))

        doc.close()
        parsed = ParsedDocument(
            source_path=str(pdf_path),
            doc_id=doc_id,
            pages=pages,
            total_pages=len(pages)
        )
        logger.info("Parsed %d pages, extracted %d images", len(pages),
                    sum(len(p.image_paths) for p in pages))
        return parsed

    def _extract_tables(self, page: fitz.Page) -> List[str]:
        """Extract tables as markdown strings."""
        tables = []
        try:
            tabs = page.find_tables()
            for tab in tabs.tables:
                tables.append(tab.to_markdown())
        except Exception as e:
            logger.debug("Table extraction skipped: %s", e)
        return tables

    def _extract_images(self, page: fitz.Page, doc_id: str, page_idx: int) -> List[str]:
        """Extract images and save to disk."""
        image_paths = []
        img_list = page.get_images(full=True)

        for img_idx, img in enumerate(img_list):
            xref = img[0]
            try:
                base_image = page.parent.extract_image(xref)
                image_bytes = base_image["image"]
                ext = base_image["ext"]

                import io
                pil_img = Image.open(io.BytesIO(image_bytes))
                if pil_img.width < self.min_image_size or pil_img.height < self.min_image_size:
                    continue

                filename = f"{doc_id}_p{page_idx+1}_img{img_idx}.{ext}"
                save_path = self.image_output_dir / filename
                save_path.write_bytes(image_bytes)
                image_paths.append(str(save_path))
            except Exception as e:
                logger.warning("Failed to extract image xref=%d: %s", xref, e)

        return image_paths


def batch_parse_pdf_directory(directory: Path = None) -> List[ParsedDocument]:
    """Parse all PDFs in a directory."""
    directory = directory or Config.RAW_DATA_DIR
    directory = Path(directory).resolve()
    
    logger.info("Looking for PDFs in: %s", directory)
    logger.info("Directory exists: %s", directory.exists())
    
    if not directory.exists():
        logger.error("Directory does not exist: %s", directory)
        return []
    
    pdf_files = list(directory.glob("*.pdf"))
    logger.info("Found %d PDF file(s): %s", len(pdf_files), [f.name for f in pdf_files])
    
    parser = PDFParser()
    results = []
    for pdf_file in pdf_files:
        try:
            logger.info("Parsing: %s", pdf_file.name)
            results.append(parser.parse(pdf_file))
            logger.info("Successfully parsed: %s", pdf_file.name)
        except Exception as e:
            logger.error("Failed to parse %s: %s", pdf_file.name, e)
            import traceback
            logger.error(traceback.format_exc())
    return results