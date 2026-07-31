"""Trace exactly where audio embedding fails."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.ingestion.audio_processor import AudioProcessor
from src.embeddings.multimodal_fusion import MultimodalFusion
from src.retrieval.vector_store import VectorStore
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

print("=" * 60)
print("EMBEDDING PIPELINE DIAGNOSTIC")
print("=" * 60)

# Step 1: Transcribe
print("\n1. TRANSCRIBING...")
ap = AudioProcessor()
raw_dir = Path("data/raw")
audio_files = list(raw_dir.glob("*.mp3")) + list(raw_dir.glob("*.mp4"))

if not audio_files:
    print("❌ No audio files found")
    sys.exit(1)

text = ap.transcribe(audio_files[0])
print(f"   Text length: {len(text) if text else 0}")
print(f"   Preview: {text[:100] if text else 'NONE'}...")

if not text:
    print("❌ Transcription failed")
    sys.exit(1)

# Step 2: Create chunks
print("\n2. CREATING CHUNKS...")
from src.ingestion.chunker import TextChunker
chunker = TextChunker()
chunks = chunker.chunk_with_metadata(text, source=str(audio_files[0].name), page_num=1)
for c in chunks:
    c["modality"] = "audio_transcription"
    c["file_type"] = "audio"
    c["upload_time"] = "2024-01-01T00:00:00"

print(f"   Chunks: {len(chunks)}")
for i, c in enumerate(chunks[:3]):
    print(f"   Chunk {i}: {len(c.get('text', ''))} chars")

# Step 3: Embed
print("\n3. EMBEDDING...")
fusion = MultimodalFusion()
print(f"   Fusion object: {fusion}")
print(f"   Text embedder: {fusion.text_embedder}")

try:
    embedded = fusion.embed_batch(chunks)
    print(f"   ✓ Embedding succeeded")
    print(f"   Embedded count: {len(embedded)}")

    if embedded:
        print(f"   First item keys: {list(embedded[0].keys())}")
        print(f"   Has 'embedding': {'embedding' in embedded[0]}")
        if 'embedding' in embedded[0]:
            emb = embedded[0]['embedding']
            print(f"   Embedding type: {type(emb)}")
            print(f"   Embedding length: {len(emb) if hasattr(emb, '__len__') else 'N/A'}")
    else:
        print("   ❌ embed_batch returned EMPTY list")

except Exception as e:
    print(f"   ❌ Embedding FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 4: Store
print("\n4. STORING...")
vs = VectorStore(collection_name="test_debug_collection")
print(f"   Collection: {vs.collection_name}")
print(f"   Initial count: {vs.count()}")

try:
    vs.add_documents(embedded)
    print(f"   ✓ Storage succeeded")
    print(f"   Final count: {vs.count()}")
except Exception as e:
    print(f"   ❌ Storage FAILED: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)