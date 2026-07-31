"""StatVision RAG - Streamlit main application.

Features:
- Multimodal ingestion: PDF, Video (MP4), Audio (MP3/WAV), Images
- Persistent per-user vector collections for privacy/security
- Tracks processed files to avoid re-processing
- Works both locally and online (HuggingFace Spaces, etc.)
"""
import sys
import logging
import uuid
import hashlib
import json
from pathlib import Path
from datetime import datetime

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.config import Config
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.graph_analyzer import GraphAnalyzer
from src.ingestion.chunker import TextChunker
from src.ingestion.audio_processor import AudioProcessor
from src.embeddings.multimodal_fusion import MultimodalFusion
from src.retrieval.vector_store import VectorStore
from src.retrieval.reranker import Reranker
from src.generation.prompt_builder import PromptBuilder
from src.generation.llm_client import LLMClient
from src.generation.post_processor import PostProcessor
from src.security.prompt_guard import PromptGuard
from app.components.uploader import render_uploader
from app.components.chat import render_chat
from app.components.theme import inject_theme, page_header, section_title

# Setup logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title=Config.APP_TITLE,
    page_icon=Config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# USER ISOLATION / SECURITY
# ============================================================

def get_user_id() -> str:
    """Generate or retrieve a unique, persistent user ID."""
    if "user_id" not in st.session_state:
        raw_id = str(uuid.uuid4())
        st.session_state.user_id = hashlib.sha256(raw_id.encode()).hexdigest()[:16]
        logger.info("New user session: %s...", st.session_state.user_id[:8])
    return st.session_state.user_id


def get_user_collection_name() -> str:
    """Each user gets their own ChromaDB collection."""
    return f"user_{get_user_id()}"


# ============================================================
# PROCESSED FILES TRACKER (prevents re-processing)
# ============================================================

def get_processed_files_path() -> Path:
    """Path to the JSON file that tracks processed files per user."""
    return Config.PROCESSED_DATA_DIR / f"processed_{get_user_id()}.json"


def load_processed_files() -> set:
    """Load set of already-processed file hashes."""
    path = get_processed_files_path()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return set(data.get("files", []))
        except Exception:
            pass
    return set()


def save_processed_files(file_hashes: set):
    """Save processed file hashes to disk."""
    path = get_processed_files_path()
    path.write_text(json.dumps({
        "files": list(file_hashes),
        "last_updated": datetime.now().isoformat()
    }), encoding="utf-8")


def get_file_hash(filepath: Path) -> str:
    """Generate a hash of file content to detect duplicates."""
    try:
        content = filepath.read_bytes()
        return hashlib.md5(content).hexdigest()[:16]
    except Exception:
        return hashlib.md5(str(filepath).encode()).hexdigest()[:16]


# ============================================================
# SERVICES
# ============================================================

def get_services():
    """Initialize or retrieve services."""
    user_collection = get_user_collection_name()

    if "services" not in st.session_state:
        logger.info("Initializing services for: %s...", user_collection)
        st.session_state.services = {
            "parser": PDFParser(),
            "graph_analyzer": GraphAnalyzer(),
            "chunker": TextChunker(),
            "audio_processor": AudioProcessor(),
            "fusion": MultimodalFusion(),
            "reranker": Reranker(),
            "prompt_builder": PromptBuilder(),
            "llm": LLMClient(),
            "post_processor": PostProcessor(),
            "guard": PromptGuard(),
        }

    if "vector_store" not in st.session_state or st.session_state.get("current_collection") != user_collection:
        st.session_state.services["vector_store"] = VectorStore(collection_name=user_collection)
        st.session_state.current_collection = user_collection
        logger.info("Switched to collection: %s", user_collection)

    return st.session_state.services


# ============================================================
# MULTIMODAL INGESTION (with duplicate prevention)
# ============================================================

def process_documents():
    """Ingest new documents. Skips already-processed files."""
    services = get_services()

    st.info(f"🔐 User: {get_user_id()[:8]}... | Collection: {get_user_collection_name()}")

    # Get all files in raw directory
    all_files = [f for f in Config.RAW_DATA_DIR.iterdir() if f.is_file()]

    if not all_files:
        st.warning("No files in upload folder. Please upload first.")
        return

    # Load already-processed file hashes
    processed_hashes = load_processed_files()

    # Filter out already-processed files
    new_files = []
    skipped_files = []
    for f in all_files:
        fhash = get_file_hash(f)
        if fhash in processed_hashes:
            skipped_files.append(f.name)
        else:
            new_files.append(f)

    if skipped_files:
        st.info(f"⏭️ Skipped {len(skipped_files)} already-processed file(s)")
        for name in skipped_files[:3]:
            st.caption(f"  • {name}")

    if not new_files:
        st.success("✅ All files already processed! Nothing new to ingest.")
        return

    # Categorize new files
    pdf_files = [f for f in new_files if f.suffix.lower() == '.pdf']
    video_files = [f for f in new_files if f.suffix.lower() in ['.mp4', '.mov', '.avi', '.mkv', '.webm']]
    audio_files = [f for f in new_files if f.suffix.lower() in ['.mp3', '.wav', '.m4a', '.flac', '.ogg']]
    image_files = [f for f in new_files if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff']]

    st.info(f"📂 New files: {len(pdf_files)} PDFs, {len(video_files)} videos, {len(audio_files)} audio, {len(image_files)} images")

    all_documents = []
    processed_count = {"pdf": 0, "video": 0, "audio": 0, "image": 0}
    successfully_processed_hashes = set()  # ONLY files that actually get embedded

    # ========== PROCESS PDFs ==========
    if pdf_files:
        st.info("📚 Parsing PDFs...")
        for pdf_file in pdf_files:
            try:
                with st.spinner(f"Parsing {pdf_file.name}..."):
                    doc = services["parser"].parse(pdf_file)
                    st.text(f"  ✓ {pdf_file.name}: {doc.total_pages} pages")

                    for page in doc.pages:
                        if page.text.strip():
                            chunks = services["chunker"].chunk_with_metadata(
                                page.text, source=str(pdf_file.name), page_num=page.page_num
                            )
                            for c in chunks:
                                c["file_type"] = "pdf"
                                c["upload_time"] = datetime.now().isoformat()
                            all_documents.extend(chunks)

                        for img_idx, img_path in enumerate(page.image_paths):
                            desc = services["graph_analyzer"].describe(Path(img_path))
                            if desc:
                                all_documents.append({
                                    "text": desc,
                                    "source": str(pdf_file.name),
                                    "page_num": page.page_num,
                                    "image_path": img_path,
                                    "modality": "graph_description",
                                    "file_type": "pdf_image",
                                    "upload_time": datetime.now().isoformat(),
                                    "id": f"pdf_{doc.doc_id}_p{page.page_num}_img{img_idx}"
                                })
                processed_count["pdf"] += 1
                successfully_processed_hashes.add(get_file_hash(pdf_file))
            except Exception as e:
                st.error(f"❌ {pdf_file.name}: {e}")
                logger.error("PDF error: %s", e, exc_info=True)

    # ========== PROCESS VIDEOS ==========
    if video_files:
        st.info("🎬 Processing videos...")
        for video_file in video_files:
            try:
                with st.spinner(f"Transcribing {video_file.name}..."):
                    text = services["audio_processor"].transcribe(video_file)

                    if text and text.strip():
                        chunks = services["chunker"].chunk_with_metadata(
                            text, source=str(video_file.name), page_num=1
                        )
                        for c in chunks:
                            c["modality"] = "video_transcription"
                            c["file_type"] = "video"
                            c["upload_time"] = datetime.now().isoformat()
                        all_documents.extend(chunks)
                        st.text(f"  ✓ {video_file.name}: {len(text)} chars")
                        processed_count["video"] += 1
                        successfully_processed_hashes.add(get_file_hash(video_file))
                    else:
                        st.warning(f"  ⚠️ {video_file.name}: No speech detected or empty transcription")
            except Exception as e:
                st.error(f"❌ {video_file.name}: {e}")
                logger.error("Video error: %s", e, exc_info=True)

    # ========== PROCESS AUDIO ==========
    if audio_files:
        st.info("🔊 Processing audio...")
        for audio_file in audio_files:
            try:
                with st.spinner(f"Transcribing {audio_file.name}..."):
                    text = services["audio_processor"].transcribe(audio_file)

                    if text and text.strip():
                        chunks = services["chunker"].chunk_with_metadata(
                            text, source=str(audio_file.name), page_num=1
                        )
                        for c in chunks:
                            c["modality"] = "audio_transcription"
                            c["file_type"] = "audio"
                            c["upload_time"] = datetime.now().isoformat()
                        all_documents.extend(chunks)
                        st.text(f"  ✓ {audio_file.name}: {len(text)} chars")
                        processed_count["audio"] += 1
                        successfully_processed_hashes.add(get_file_hash(audio_file))
                    else:
                        st.warning(f"  ⚠️ {audio_file.name}: No speech detected or empty transcription")
            except Exception as e:
                st.error(f"❌ {audio_file.name}: {e}")
                logger.error("Audio error: %s", e, exc_info=True)

    # ========== PROCESS IMAGES ==========
    if image_files:
        st.info("🖼️ Processing images...")
        for img_file in image_files:
            try:
                with st.spinner(f"Analyzing {img_file.name}..."):
                    desc = services["graph_analyzer"].describe(img_file)
                    if desc:
                        all_documents.append({
                            "text": desc,
                            "source": str(img_file.name),
                            "page_num": 1,
                            "image_path": str(img_file),
                            "modality": "image_description",
                            "file_type": "image",
                            "upload_time": datetime.now().isoformat(),
                            "id": f"img_{hash(img_file.name) % 1000000}"
                        })
                        st.text(f"  ✓ {img_file.name}: described")
                        processed_count["image"] += 1
                        successfully_processed_hashes.add(get_file_hash(img_file))
                    else:
                        st.warning(f"  ⚠️ {img_file.name}: Could not describe")
            except Exception as e:
                st.error(f"❌ {img_file.name}: {e}")
                logger.error("Image error: %s", e, exc_info=True)

    # ========== STORE ==========
    if not all_documents:
        st.warning("No content extracted from any files.")
        return

    # Assign unique IDs
    for idx, doc in enumerate(all_documents):
        if "id" not in doc or not doc["id"]:
            doc["id"] = f"chunk_{get_user_id()[:8]}_{idx}"
        else:
            doc["id"] = f"{get_user_id()[:8]}_{doc['id']}_{idx}"

    st.info(f"🧠 Embedding {len(all_documents)} items...")
    with st.spinner("Embedding..."):
        try:
            embedded = services["fusion"].embed_batch(all_documents)
        except Exception as e:
            st.error(f"❌ Embedding failed: {e}")
            logger.error("Embedding error: %s", e, exc_info=True)
            return

    st.info("💾 Storing in vector database...")
    with st.spinner("Saving..."):
        try:
            services["vector_store"].add_documents(embedded)
        except Exception as e:
            st.error(f"❌ Database storage failed: {e}")
            logger.error("Storage error: %s", e, exc_info=True)
            return

    # ONLY mark files as processed AFTER successful embedding + storage
    processed_hashes.update(successfully_processed_hashes)
    save_processed_files(processed_hashes)

    # Move ONLY successfully processed files to processed folder
    for f in new_files:
        if get_file_hash(f) in successfully_processed_hashes:
            try:
                dest = Config.PROCESSED_DATA_DIR / f.name
                counter = 1
                while dest.exists():
                    dest = Config.PROCESSED_DATA_DIR / f"{f.stem}_{counter}{f.suffix}"
                    counter += 1
                f.rename(dest)
            except Exception as e:
                logger.warning("Could not move %s: %s", f.name, e)

    st.success(f"✅ Ingested {len(embedded)} chunks! (Skipped {len(skipped_files)} duplicates)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PDFs", processed_count["pdf"])
    c2.metric("Videos", processed_count["video"])
    c3.metric("Audio", processed_count["audio"])
    c4.metric("Images", processed_count["image"])

    st.rerun()


# ============================================================
# QUERY HANDLER
# ============================================================

def handle_query(query: str) -> dict:
    """RAG pipeline - searches only this user's data."""
    services = get_services()

    try:
        safe_query = services["guard"].guard(query)
    except ValueError as e:
        return {"answer": f"🛡️ Security: {e}", "citations": [], "images": [], "confidence": 0.0}

    query_embedding = services["fusion"].text_embedder.embed(safe_query).tolist()[0]

    results = services["vector_store"].search(
        query_embedding,
        top_k=Config.TOP_K_RETRIEVE * 2,
        threshold=0.30
    )

    # Debug
    with st.sidebar:
        st.markdown("---")
        st.markdown("**🔍 Debug**")
        st.text(f"User: {get_user_id()[:8]}...")
        st.text(f"DB: {get_user_collection_name()}")
        st.text(f"Retrieved: {len(results)} chunks")
        for i, r in enumerate(results[:3]):
            meta = r.get("metadata", {})
            st.text(f"  {i+1}. sim={r['similarity']:.3f} | {meta.get('file_type','text')} | {meta.get('source','unknown')[:15]}...")

    if not results:
        return {
            "answer": "I couldn't find relevant info in your documents. Try:\n1. Upload a document\n2. Rephrase your question",
            "citations": [],
            "images": [],
            "confidence": 0.0
        }

    reranked = services["reranker"].rerank(safe_query, results, top_k=Config.TOP_K_RERANK)
    prompt = services["prompt_builder"].build(safe_query, reranked)
    llm_response = services["llm"].generate(prompt, system=Config.APP_TITLE)

    context_text = " ".join([r.get("text", "") for r in reranked])
    processed = services["post_processor"].process(llm_response["text"], context_text)

    image_paths = []
    for r in reranked:
        meta = r.get("metadata", {})
        if meta.get("image_path"):
            image_paths.append(meta["image_path"])

    return {
        "answer": processed["answer"],
        "citations": processed["citations"],
        "images": image_paths[:3],
        "confidence": processed["confidence"],
        "needs_review": processed["needs_review"]
    }


def clear_user_data():
    """Delete this user's collection and processed files tracker."""
    services = get_services()
    try:
        services["vector_store"].delete_collection()
        tracker = get_processed_files_path()
        if tracker.exists():
            tracker.unlink()
        st.success("🗑️ Your data cleared!")
        st.session_state.current_collection = None
        st.rerun()
    except Exception as e:
        st.error(f"Failed: {e}")


# ============================================================
# MAIN UI
# ============================================================

def main():
    inject_theme()

    page_header(
        icon=Config.APP_ICON,
        title=Config.APP_TITLE,
        subtitle="Ask questions about your statistical documents, graphs, and lectures.",
        badge="Private per-user storage",
    )

    with st.sidebar:
        section_title("Controls")
        st.caption(f"Session {get_user_id()[:8]}… · {get_user_collection_name()}")

        if st.button("Process documents", type="primary", use_container_width=True):
            process_documents()

        if st.button("Clear my data", use_container_width=True):
            clear_user_data()

        st.divider()
        section_title("Status")
        services = get_services()
        db_count = services["vector_store"].count()
        m1, m2 = st.columns(2)
        m1.metric("DB items", db_count)
        m2.metric("LLM", "On" if services["llm"].is_available() else "Off")
        st.metric("Processed files", len(load_processed_files()))

        st.divider()
        section_title("Supported files")
        st.caption("PDF · MP4/MOV · MP3/WAV · PNG/JPG")

    col1, col2 = st.columns([1, 2], gap="medium")

    with col1:
        with st.container(border=True):
            uploaded = render_uploader()
            if uploaded:
                st.toast(f"{len(uploaded)} file(s) uploaded — click Process to analyze.")

    with col2:
        with st.container(border=True):
            render_chat(on_submit=handle_query)


if __name__ == "__main__":
    main()