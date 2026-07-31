from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
import fitz

print("=" * 50)
print("RAW DATA DIR:", Config.RAW_DATA_DIR)
print("RAW DATA DIR exists:", Config.RAW_DATA_DIR.exists())
print("Files in raw dir:", list(Config.RAW_DATA_DIR.glob("*")))
print("PDF files found:", list(Config.RAW_DATA_DIR.glob("*.pdf")))
print("=" * 50)

pdf_files = list(Config.RAW_DATA_DIR.glob("*.pdf"))
if pdf_files:
    pdf_path = pdf_files[0]
    print(f"Trying to open: {pdf_path}")
    try:
        doc = fitz.open(str(pdf_path))
        print(f"Success! Pages: {len(doc)}")
        for i, page in enumerate(doc[:2]):
            text = page.get_text()
            images = page.get_images()
            print(f"  Page {i+1}: {len(text)} chars, {len(images)} images")
        doc.close()
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
else:
    print("No PDF files found!")