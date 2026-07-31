"""Streamlit chat interface component."""
import streamlit as st
from typing import Callable, List, Dict

from app.components.theme import section_title


def render_chat(
    on_submit: Callable[[str], Dict],
    on_clear: Callable = None
):
    """Render chat history and input box."""
    section_title("Ask a question", "About a graph, table, or concept in your documents")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                st.caption(f"Citations: {', '.join(msg['citations'])}")
            if msg.get("images"):
                for img in msg["images"]:
                    st.image(img, width=300)

    # Input
    if prompt := st.chat_input("Ask about a graph, table, or concept..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Analyzing documents..."):
            response = on_submit(prompt)

        with st.chat_message("assistant"):
            st.markdown(response.get("answer", "No response generated."))
            if response.get("citations"):
                st.caption(f"📎 Citations: {', '.join(response['citations'])}")
            if response.get("images"):
                cols = st.columns(len(response["images"]))
                for idx, img_path in enumerate(response["images"]):
                    with cols[idx]:
                        st.image(img_path, use_container_width=True)
            if response.get("confidence") is not None:
                st.progress(
                    min(response["confidence"], 1.0),
                    text=f"{response['confidence']:.0%} confidence"
                )

        st.session_state.messages.append({
            "role": "assistant",
            "content": response.get("answer", ""),
            "citations": response.get("citations", []),
            "images": response.get("images", []),
            "confidence": response.get("confidence")
        })

    if on_clear and st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        on_clear()
        st.rerun()
