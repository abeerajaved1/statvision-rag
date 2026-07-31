"""Streamlit viewer for retrieved graphs and images."""
import streamlit as st
from pathlib import Path
from typing import List, Dict


def render_image_grid(image_paths: List[str], captions: List[str] = None):
    """Display retrieved images in a grid."""
    if not image_paths:
        return

    cols = st.columns(min(len(image_paths), 3))
    for idx, path in enumerate(image_paths):
        if Path(path).exists():
            with cols[idx % 3]:
                st.image(str(path), caption=captions[idx] if captions and idx < len(captions) else None, use_container_width=True)


def render_retrieval_results(results: List[Dict]):
    """Display retrieved chunks with metadata."""
    if not results:
        st.info("No relevant documents retrieved.")
        return

    st.subheader("🔍 Retrieved Context")
    for idx, res in enumerate(results, 1):
        meta = res.get("metadata", {})
        sim = res.get("similarity", res.get("rerank_score", 0))
        with st.expander(f"Result {idx} | Similarity: {sim:.3f} | Page: {meta.get('page_num', '?')}"):
            st.markdown(f"**Source:** {meta.get('source', 'unknown')}")
            st.markdown(f"**Modality:** {meta.get('modality', 'text')}")
            st.markdown(res.get("text", "")[:800] + "...")

            if meta.get("image_path") and Path(meta["image_path"]).exists():
                st.image(meta["image_path"], caption="Retrieved Graph")
