"""Streamlit file upload component."""
import streamlit as st
from pathlib import Path
from typing import List

from src.config import Config
from app.components.theme import section_title


def render_uploader() -> List[Path]:
    """Render file upload widget and return saved file paths."""
    section_title("Upload documents", "PDF, audio lectures, or video tutorials")

    uploaded = st.file_uploader(
        "Choose files",
        type=["pdf", "mp3", "wav", "mp4", "m4a", "mov"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    saved_paths = []
    if uploaded:
        Config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        for file in uploaded:
            save_path = Config.RAW_DATA_DIR / file.name
            with open(save_path, "wb") as f:
                f.write(file.getbuffer())
            saved_paths.append(save_path)
        st.success(f"Saved {len(saved_paths)} file(s)")

    return saved_paths
