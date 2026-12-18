# Lung Cancer Risk Prediction Platform

- https://cancer-project.streamlit.app/

A modular, research-oriented Streamlit application for lung cancer risk estimation using the supplied tabular dataset.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`.

## Project structure

- `app.py`: Streamlit overview entry point.
- `pages/`: Streamlit application pages.
- `src/data/`: Dataset loading, validation, and batch utilities.
- `src/preprocessing/`: Leakage-safe splits and preprocessing.
- `src/ml/`: Training, evaluation, prediction, model laboratory, and explanations.
- `src/analytics/`: Source-backed dataset analysis.
- `src/reporting.py`: Anonymized session reports and exports.
- `models/`: Baseline pipeline and verified model metadata.
- `tests/`: Unit, integration, UI, and quality tests.

## Data

The supplied dataset contains 50,000 rows and 11 columns. `patient_id` is excluded from modeling, and `lung_cancer` is the target. The application treats `alcohol_consumption` missing values through training-fold preprocessing.

## Important limitation

This application is educational and research-oriented. It is not a clinically validated diagnostic system and must not replace professional medical assessment.

## Test

```bash
python -m pytest tests -q
```

## Secrets

Do not commit API keys or Streamlit secrets. Store runtime secrets in `.streamlit/secrets.toml` locally or Streamlit Community Cloud secrets. The repository `.gitignore` excludes environment and secret files.
