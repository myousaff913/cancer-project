import pandas as pd
import streamlit as st

from src.data.batch import batch_probabilities, validate_batch
from src.ml.predict import load_pipeline
from src.reporting import create_session_record
from src.ui import apply_theme, disclaimer

st.set_page_config(page_title="Batch Prediction", page_icon="LC", layout="wide")
apply_theme()
disclaimer()

st.title("Batch Prediction")
st.caption("Upload one CSV using the exact predictor column names")

uploaded = st.file_uploader("Dataset CSV", type=["csv"])
if uploaded:
    if uploaded.size > 10 * 1024 * 1024:
        st.error("The uploaded CSV exceeds the 10 MB limit.")
    else:
        try:
            frame = pd.read_csv(uploaded)
            if len(frame) > 5000:
                st.error("Batch uploads are limited to 5,000 rows.")
                st.stop()

            valid, errors = validate_batch(frame)

            if valid.empty:
                st.warning("No valid rows were found.")
            else:
                pipeline = load_pipeline("models/baseline_pipeline.joblib")
                probabilities = batch_probabilities(pipeline, valid)
                result = valid.copy()
                result["estimated_probability"] = probabilities
                st.success(f"Processed {len(result)} valid rows")
                st.dataframe(result, width="stretch")

                csv = result.to_csv(index=False).encode("utf-8")
                st.download_button("Download anonymized results", csv, "lung_cancer_predictions.csv", "text/csv")

                if "prediction_history" not in st.session_state:
                    st.session_state.prediction_history = []
                if "batch_history_fingerprint" not in st.session_state:
                    st.session_state.batch_history_fingerprint = None

                fingerprint = (uploaded.name, uploaded.size, len(valid), tuple(probabilities))
                if st.session_state.batch_history_fingerprint != fingerprint:
                    for probability in probabilities:
                        st.session_state.prediction_history.append(
                            create_session_record(probability, 0.5221468249519255)
                        )
                    st.session_state.batch_history_fingerprint = fingerprint

            if errors:
                st.subheader("Row validation errors")
                st.dataframe(pd.DataFrame(errors), width="stretch")
        except Exception:
            st.error("The uploaded CSV could not be validated. Check the column names and values.")
