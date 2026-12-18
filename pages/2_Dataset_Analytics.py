import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics.analysis import categorical_cardinality, numeric_quality, quality_summary
from src.data.loader import load_dataset
from src.ui import apply_theme, disclaimer

st.set_page_config(page_title="Dataset Analytics", page_icon="LC", layout="wide")
apply_theme()
disclaimer()

st.title("Dataset Analytics")
st.caption("Source-backed quality and distribution analysis")

try:
    frame = load_dataset()
    quality = quality_summary(frame)

    cards = st.columns(4)
    cards[0].metric("Rows", f"{quality['row_count']:,}")
    cards[1].metric("Columns", quality["column_count"])
    cards[2].metric("Duplicate rows", quality["duplicate_rows"])
    cards[3].metric("Missing alcohol values", quality["missing_values"].get("alcohol_consumption", 0))

    left, right = st.columns(2)
    with left:
        st.subheader("Target distribution")
        target_frame = pd.DataFrame(
            {"label": list(quality["target_counts"]), "count": list(quality["target_counts"].values())}
        )
        st.plotly_chart(px.bar(target_frame, x="label", y="count", color="label"), width="stretch")

    with right:
        st.subheader("Age distribution")
        st.plotly_chart(px.histogram(frame, x="age", nbins=30), width="stretch")

    st.subheader("Numeric quality")
    st.dataframe(numeric_quality(frame), width="stretch")

    st.subheader("Categorical cardinality")
    st.dataframe(categorical_cardinality(frame), width="stretch")
except Exception:
    st.error("Dataset analytics are unavailable because the source CSV could not be loaded or validated.")
