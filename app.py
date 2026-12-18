from pathlib import Path

import streamlit as st

from src.data.loader import load_dataset_quality
from src.ui import apply_theme, disclaimer, metric_card


st.set_page_config(
    page_title="Lung Cancer Risk Platform",
    page_icon="LC",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

st.sidebar.title("LungCare AI")
st.sidebar.caption("Smart screening · Early risk assessment")

st.markdown(
    """
    <div class="reference-hero">
      <div class="brand-row">
        <div class="brand-mark">♡</div>
        <div class="brand-name">LungCare AI</div>
        <div class="ai-badge">AI Powered</div>
      </div>
      <h1>Lung Cancer Prediction</h1>
      <p>Smart screening · Early risk assessment</p>
      <div class="hero-result">
        <div class="hero-result-label">PREDICTION RESULT</div>
        <div class="hero-result-status">Awaiting assessment</div>
        <div class="hero-result-note">Complete the risk assessment to generate an estimate</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

disclaimer()

try:
    summary = load_dataset_quality()
    row_count = summary["row_count"]
    target_counts = summary["target_counts"]
except Exception:
    row_count = None
    target_counts = {}

st.markdown('<div class="patient-overview"><div class="overview-title">Patient Health Overview</div></div>', unsafe_allow_html=True)

columns = st.columns(4)
with columns[0]:
    metric_card("Model accuracy", "65.1%")
with columns[1]:
    metric_card("Dataset rows", f"{row_count:,}" if row_count else "Unavailable")
with columns[2]:
    metric_card("Target: Yes", f"{target_counts.get('Yes', 0):,}" if target_counts else "Unavailable")
with columns[3]:
    metric_card("Baseline ROC-AUC", "73.5%")

st.markdown('<div class="overview-divider"><span></span><small>Dashboard preview</small></div>', unsafe_allow_html=True)

st.subheader("Research scope")
left, right = st.columns(2)
with left:
    st.markdown("**Available workflows**")
    st.write("- Verified dataset overview")
    st.write("- Logistic baseline prediction")
    st.write("- Model coefficient explanation")
with right:
    st.markdown("**Current limitations**")
    st.write("- Not externally or prospectively validated")
    st.write("- Educational use only")
    st.write("- Legacy `gui.py` retained as prototype")

st.divider()
st.caption("Use the pages in the sidebar to navigate the platform.")
