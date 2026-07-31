# 📊 StatVision-RAG

**Multimodal RAG System for Statistical & Analytical Documents**

A production-ready, 100% free and open-source Retrieval-Augmented Generation (RAG) system that ingests statistical books (PDFs), analyzes their graphs/charts using local Vision LLMs, and answers complex queries with cited evidence.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **PDF Ingestion** | Extracts text, tables, and images from complex PDF layouts |
| 📈 **Graph Analysis** | Uses local Vision LLM (LLaVA) to describe statistical graphs |
| 🔊 **Audio/Video** | Transcribes lectures via Whisper for text-based retrieval |
| 🧠 **Unified Vector Space** | Text (BGE-M3) + Image (CLIP) embeddings in one store |
| 🔒 **Security** | Prompt injection detection & input sanitization |
| 🐳 **Docker Ready** | One-command deployment with Docker Compose |
| ⚙️ **Fully Configurable** | All settings in `.env` — zero hardcoded values |

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  Prompt Guard   │  ← Security check
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Embed Query    │  ← BGE-M3 / CLIP
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Vector Search  │  ← ChromaDB (cosine similarity)
│  + BM25 Hybrid  │
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Rerank (BGE)   │  ← Cross-encoder refinement
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Build Prompt   │  ← skills.md + context + query
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Local LLM      │  ← Ollama (Llama 3.2 / Qwen2-VL)
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Post-Process   │  ← Citations, confidence, cleanup
└─────────────────┘
    │
    ▼
Answer + Graph Images + Source Citations
```

---

## 🚀 Quick Start

### 1. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### 2. Pull Required Models

```bash
ollama pull nomic-embed-text
ollama pull llava
ollama pull llama3.2
```

### 3. Set Up Python Environment

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Configure Environment

Edit `.env` file to match your setup. Defaults work for local development.

```bash
# Key settings (already configured in .env)
OLLAMA_BASE_URL=http://localhost:11434
TEXT_EMBED_MODEL=BAAI/bge-m3
OLLAMA_TEXT_MODEL=llama3.2
OLLAMA_VISION_MODEL=llava
```

### 5. Run the Application

```bash
streamlit run app/main.py
```

Open `http://localhost:8501` in your browser.

---

## 📁 Project Structure

```
statvision-rag/
├── .env                          # All configuration (no hardcoded values)
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Container definition
├── docker-compose.yml            # Ollama + App orchestration
├── src/
│   ├── config.py                 # Central config loader
│   ├── ingestion/                # PDF, audio, graph parsing
│   ├── embeddings/               # Text & image embedders
│   ├── retrieval/                # Vector DB, hybrid search, reranker
│   ├── generation/               # Prompt builder, LLM client, post-processor
│   └── security/                 # Prompt injection guard
├── app/
│   ├── main.py                   # Streamlit UI entry point
│   └── components/               # UI components (chat, uploader, viewer)
├── config/
│   ├── skills.md                 # LLM behavior rules
│   └── prompts/                  # Prompt templates
├── data/
│   ├── raw/                      # Upload PDFs here
│   ├── processed/                # Extracted images, chunks
│   └── vector_db/                # ChromaDB persistent storage
├── notebooks/                    # Jupyter notebooks for testing
└── tests/                        # Unit tests
```

---

## 🐳 Docker Deployment

### Option A: Docker Compose (Recommended)

```bash
docker-compose up -d
```

This starts:
- **Ollama** service on port 11434
- **StatVision** app on port 8501

Access at: `http://localhost:8501`

### Option B: Manual Docker

```bash
# Build
docker build -t statvision-rag .

# Run (ensure Ollama is running locally)
docker run -p 8501:8501 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -v $(pwd)/data:/app/data \
  statvision-rag
```

---

## 📖 Usage Guide

### 1. Upload Documents

- Drop PDFs, audio, or video files into the upload area
- Files are saved to `data/raw/`

### 2. Process Documents

- Click **"🚀 Process Documents"** in the sidebar
- System will:
  - Parse PDFs (text + images + tables)
  - Analyze graphs with Vision LLM
  - Transcribe audio with Whisper
  - Embed everything into ChromaDB

### 3. Ask Questions

Examples:
- *"What was the GDP growth trend in Chapter 3?"*
- *"Explain the correlation shown in Figure 2.5"*
- *"What does the histogram on page 45 represent?"*

The system will:
- Retrieve relevant text chunks
- Show the original graph images
- Cite page numbers and figure references
- Highlight confidence score

---

## ⚙️ Configuration

All settings are in `.env`. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_TEXT_MODEL` | `llama3.2` | Text generation model |
| `OLLAMA_VISION_MODEL` | `llava` | Graph analysis model |
| `TEXT_EMBED_MODEL` | `BAAI/bge-m3` | Text embedding model |
| `IMAGE_EMBED_MODEL` | `openai/clip-vit-base-patch32` | Image embedding model |
| `CHUNK_SIZE` | `512` | Text chunk size |
| `TOP_K_RETRIEVE` | `5` | Number of chunks to retrieve |
| `TOP_K_RERANK` | `3` | Final chunks after reranking |
| `SIMILARITY_THRESHOLD` | `0.70` | Minimum similarity score |
| `ENABLE_PROMPT_GUARD` | `true` | Enable injection protection |

---

## 🧪 Testing

```bash
pytest tests/ -v
```

---

## 🔒 Security Features

- **Prompt Injection Detection**: Regex + keyword blocking
- **Input Sanitization**: Removes special tokens, length limits
- **Output Validation**: Confidence scoring against hallucination
- **Role Anchoring**: Strong system prompts prevent behavior override

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **LLM** | Ollama (Llama 3.2, LLaVA, Qwen2-VL) |
| **Embeddings** | sentence-transformers (BGE-M3, CLIP) |
| **Vector DB** | ChromaDB |
| **RAG Framework** | LangChain + Custom orchestration |
| **PDF Parsing** | PyMuPDF + Unstructured |
| **Audio** | OpenAI Whisper (local) |
| **UI** | Streamlit |
| **Deployment** | Docker + Docker Compose |

---

## 📜 License

MIT License — free for academic and commercial use.

---

**Built for:** Abeera's Multimodal RAG Project  
**Stack:** 100% Free & Open Source  
**Status:** Production Ready ✅
