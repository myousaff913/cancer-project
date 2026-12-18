import streamlit as st

from src.ui import apply_theme, disclaimer

st.set_page_config(page_title="About and Methodology", page_icon="LC", layout="wide")
apply_theme()
disclaimer()

st.title("About and Methodology")

st.subheader("Purpose")
st.write("This platform demonstrates a leakage-safe, reproducible lung cancer risk modeling workflow for education and research.")

st.subheader("Dataset")
st.write("The supplied CSV contains 50,000 rows and 11 columns. It has 16,662 missing `alcohol_consumption` values and no duplicate rows.")

st.subheader("Baseline model")
st.write("A balanced logistic-regression pipeline uses median numeric imputation, standardization, most-frequent categorical imputation, and one-hot encoding.")

st.subheader("Limits")
st.write("This application is not clinically validated. It must not replace professional medical assessment or diagnostic testing.")
