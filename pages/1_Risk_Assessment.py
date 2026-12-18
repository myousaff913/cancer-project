import streamlit as st

from config import ALLOWED_CATEGORIES
from src.data.loader import load_dataset
from src.ml.predict import load_pipeline, predict_probability
from src.ml.explain import individual_contributions
from src.reporting import create_session_record
from src.ui import apply_theme, disclaimer

st.set_page_config(page_title="Risk Assessment", page_icon="LC", layout="wide")
apply_theme()

disclaimer()
st.markdown(
    """
    <div class="assessment-header">
      <div class="brand-row compact">
        <div class="brand-mark">♡</div>
        <div class="brand-name">LungCare AI</div>
        <div class="ai-badge">AI Powered</div>
      </div>
      <h1>Lung Cancer Prediction</h1>
      <p>Smart screening · Early risk assessment</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("risk_assessment"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", min_value=18, max_value=100, value=45)
        gender = st.selectbox("Gender", sorted(ALLOWED_CATEGORIES["gender"]))
        pack_years = st.number_input("Pack years", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
        radon = st.selectbox("Radon exposure", sorted(ALLOWED_CATEGORIES["radon_exposure"], key=["Low", "Medium", "High"].index))
        asbestos = st.selectbox("Asbestos exposure", sorted(ALLOWED_CATEGORIES["asbestos_exposure"]))
    with right:
        secondhand = st.selectbox("Secondhand smoke exposure", sorted(ALLOWED_CATEGORIES["secondhand_smoke_exposure"]))
        copd = st.selectbox("COPD diagnosis", sorted(ALLOWED_CATEGORIES["copd_diagnosis"]))
        alcohol = st.selectbox("Alcohol consumption", sorted(ALLOWED_CATEGORIES["alcohol_consumption"], key=["None", "Moderate", "Heavy"].index))
        family = st.selectbox("Family history", sorted(ALLOWED_CATEGORIES["family_history"]))

    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    import pandas as pd

    row = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "pack_years": pack_years,
        "radon_exposure": radon,
        "asbestos_exposure": asbestos,
        "secondhand_smoke_exposure": secondhand,
        "copd_diagnosis": copd,
        "alcohol_consumption": alcohol,
        "family_history": family,
    }])

    try:
        pipeline = load_pipeline("models/baseline_pipeline.joblib")
        probability = predict_probability(pipeline, row)
        threshold = 0.5221468249519255
        status = "Elevated estimated likelihood" if probability >= threshold else "Lower estimated likelihood"

        st.markdown(
            f"""
            <div class="live-result">
              <div class="hero-result-label">PREDICTION RESULT</div>
              <div class="hero-result-status">{status}</div>
              <div class="live-probability">{probability:.1%}</div>
              <div class="hero-result-note">Reference validation threshold: {threshold:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "prediction_history" not in st.session_state:
            st.session_state.prediction_history = []
        record = create_session_record(probability, threshold)
        if not st.session_state.prediction_history or st.session_state.prediction_history[-1]["timestamp_utc"] != record["timestamp_utc"]:
            st.session_state.prediction_history.append(record)

        st.subheader("Individual feature contributions")
        contributions = individual_contributions(pipeline, row)
        contribution_frame = pd.DataFrame(contributions).head(12)
        st.dataframe(contribution_frame[["feature", "contribution", "direction"]], width="stretch")
    except Exception as error:
        st.error("The saved model could not be used. Verify the artifact and feature schema.")
        st.caption(type(error).__name__)
