import streamlit as st

from src.ml.predict import load_pipeline
from src.ml.explain import global_feature_importance
from src.ui import apply_theme, disclaimer

st.set_page_config(page_title="Explainable AI", page_icon="LC", layout="wide")
apply_theme()
disclaimer()

st.title("Explainable AI")
st.caption("Model behavior, not medical causation")

try:
    pipeline = load_pipeline("models/baseline_pipeline.joblib")
    importance = global_feature_importance(pipeline)
    st.subheader("Global coefficient importance")
    st.bar_chart(importance.set_index("feature")["absolute_importance"])
    st.dataframe(importance, width="stretch")
except Exception:
    st.error("Global explanations are unavailable for the loaded artifact.")
