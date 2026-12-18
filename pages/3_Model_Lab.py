import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui import apply_theme, disclaimer

st.set_page_config(page_title="Model Laboratory", page_icon="LC", layout="wide")
apply_theme()
disclaimer()

st.title("ML Model Laboratory")
st.caption("Verified cross-validation comparison")

comparison_path = Path("models/model_comparison.json")
if comparison_path.exists():
    payload = json.loads(comparison_path.read_text(encoding="utf-8"))
    comparison = pd.DataFrame(payload["comparison"])

    st.subheader("Cross-validation summary")
    st.dataframe(comparison, width="stretch")

    chart = px.bar(comparison, x="model", y="roc_auc_mean", error_y="roc_auc_std", title="Mean ROC-AUC")
    st.plotly_chart(chart, width="stretch")

    st.caption(payload["data_leakage_guard"])
else:
    st.info("The model comparison artifact is unavailable. Run the model laboratory pipeline first.")
