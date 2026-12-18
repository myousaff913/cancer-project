from pathlib import Path

import streamlit as st


def apply_theme() -> None:
    """Apply the shared Streamlit design system."""
    css_path = Path(__file__).resolve().parents[1] / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def disclaimer() -> None:
    """Render the required research-only medical disclaimer."""
    st.markdown(
        '<div class="disclaimer"><strong>Educational and research use only.</strong> '
        'This estimate is not a medical diagnosis and does not replace assessment by a '
        'qualified healthcare professional.</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str) -> None:
    """Render a stable bordered metric card."""
    st.markdown(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )
