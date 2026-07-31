"""Shared visual theme: fonts, spacing, and small clean UI primitives."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Tighten default Streamlit padding */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1100px;
}

/* Header */
.sv-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.15rem;
}
.sv-header .sv-icon {
    font-size: 1.4rem;
    line-height: 1;
}
.sv-header h1 {
    font-size: 1.35rem;
    font-weight: 700;
    margin: 0;
    color: #1F2430;
}
.sv-subtitle {
    font-size: 0.85rem;
    color: #6B7280;
    margin-bottom: 1.1rem;
}
.sv-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.75rem;
    color: #4F46E5;
    background: #EEF0FF;
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    font-weight: 500;
}

/* Section headings — small, not shouty */
.sv-section-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #1F2430;
    margin: 0 0 0.15rem 0;
}
.sv-section-hint {
    font-size: 0.8rem;
    color: #8A8F98;
    margin-bottom: 0.75rem;
}

/* Cards */
.sv-card {
    background: #FFFFFF;
    border: 1px solid #EDEEF2;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
}

/* Buttons */
div.stButton > button {
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 0.45rem 0.9rem;
    border: 1px solid #E5E7EB;
}
div.stButton > button[kind="primary"] {
    background: #4F46E5;
    border: none;
}
div.stButton > button[kind="primary"]:hover {
    background: #4338CA;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #FAFAFB;
    border-right: 1px solid #EDEEF2;
}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] .sv-section-title {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #6B7280;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: #FAFAFB;
    border: 1.5px dashed #D8DAE0;
    border-radius: 10px;
}

/* Metrics: smaller */
[data-testid="stMetricValue"] {
    font-size: 1.15rem;
}
[data-testid="stMetricLabel"] {
    font-size: 0.72rem;
    color: #8A8F98;
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 0.4rem 0.2rem;
}

/* Alerts: smaller footprint */
div[data-testid="stAlert"] {
    padding: 0.55rem 0.8rem;
    font-size: 0.85rem;
    border-radius: 8px;
}

/* Responsive: stack columns cleanly on narrow screens */
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .sv-header h1 {
        font-size: 1.15rem;
    }
}
</style>
"""


def inject_theme():
    """Call once per page render to apply the shared CSS."""
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(icon: str, title: str, subtitle: str, badge: str = None):
    """Compact header: small title instead of a giant st.title()."""
    badge_html = f'<span class="sv-badge">🔒 {badge}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="sv-header">
            <span class="sv-icon">{icon}</span>
            <h1>{title}</h1>
        </div>
        <div class="sv-subtitle">{subtitle} &nbsp; {badge_html}</div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, hint: str = None):
    """Small section heading used inside cards instead of st.subheader()."""
    hint_html = f'<div class="sv-section-hint">{hint}</div>' if hint else ""
    st.markdown(
        f'<div class="sv-section-title">{title}</div>{hint_html}',
        unsafe_allow_html=True,
    )
