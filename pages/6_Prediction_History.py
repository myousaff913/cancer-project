import streamlit as st

from src.reporting import prediction_csv, prediction_json
from src.ui import apply_theme, disclaimer

st.set_page_config(page_title="Prediction History", page_icon="LC", layout="wide")
apply_theme()
disclaimer()

st.title("Prediction History")
st.caption("Session-only anonymized records")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if st.session_state.prediction_history:
    st.dataframe(st.session_state.prediction_history, width="stretch")

    download_left, download_right = st.columns(2)
    with download_left:
        st.download_button(
            "Download history CSV",
            prediction_csv(st.session_state.prediction_history),
            "lung_cancer_history.csv",
            "text/csv",
        )
    with download_right:
        st.download_button(
            "Download history JSON",
            prediction_json(st.session_state.prediction_history),
            "lung_cancer_history.json",
            "application/json",
        )
else:
    st.info("No predictions are stored in this session.")
