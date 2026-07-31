from setuptools import setup, find_packages

setup(
    name="statvision-rag",
    version="1.0.0",
    description="Multimodal RAG System for Statistical & Analytical Documents",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "python-dotenv>=1.0.0",
        "pydantic>=2.0.0",
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "sentence-transformers>=2.7.0",
        "chromadb>=0.5.0",
        "langchain>=0.2.0",
        "PyMuPDF>=1.24.0",
        "pillow>=10.0.0",
        "openai-whisper>=20231117",
        "ollama>=0.2.0",
        "streamlit>=1.35.0",
        "numpy>=1.26.0",
        "pandas>=2.0.0",
        "tqdm>=4.66.0",
    ],
)
