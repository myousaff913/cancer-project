# GitHub Copilot Project Instructions

## Repository Goal

Extend the existing Lung Cancer Risk Prediction project into a modular, tested Streamlit application. Preserve useful code and the supplied dataset. Do not replace working functionality without evidence of a defect or architectural conflict.

## Architecture Rules

- Use Python as the only programming language for application logic.
- Keep Streamlit presentation in `app.py` and `pages/`; keep ML, data, analytics, and explanation logic in `src/` modules.
- Use relative paths anchored to `Path(__file__)` or project configuration, not notebook-only absolute paths.
- Do not train models on Streamlit reruns.
- Use Streamlit caching for data and resources.
- Keep a reusable training entry point independent of Streamlit.
- Do not duplicate preprocessing logic across UI and backend code.

## Python Standards

- Follow PEP 8 and use descriptive names.
- Add type hints to public functions and dataclass or Pydantic-like structures where practical.
- Add concise docstrings for public modules and non-obvious functions.
- Keep functions focused and avoid hidden global state.
- Use `pathlib`, standard CSV/Pandas APIs, and explicit exceptions.
- Never commit secrets or credentials.

## Dataset Rules

- Source of truth: `lung_cancer_dataset.csv` unless configuration explicitly changes it.
- Drop `patient_id` before model training and prediction.
- Target: `lung_cancer`; positive label: `Yes`; negative label: `No`.
- Valid predictor categories:
  - gender: Female, Male
  - radon_exposure: Low, Medium, High
  - asbestos_exposure: No, Yes
  - secondhand_smoke_exposure: No, Yes
  - copd_diagnosis: No, Yes
  - alcohol_consumption: None, Moderate, Heavy
  - family_history: No, Yes
- Validate schema, ranges, missing values, target values, and categorical domains before processing.
- Never fit encoders or imputers on the full dataset or test set.
- Never tune thresholds or hyperparameters on the final test set.
- Never include the identifier or a patient name in model features.

## ML Development Guidelines

- Prefer Scikit-learn `Pipeline` and `ColumnTransformer`.
- Use stratified train/validation/test splits with fixed random seeds.
- Retain a final untouched test set.
- Start with logistic regression as a transparent baseline.
- Add Random Forest, Extra Trees, HistGradientBoosting, and only justified compatible boosted/candidate models.
- Use cross-validation on training data only.
- Report accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC, PR-AUC, and confusion matrix.
- Calibrate only if it improves or is required for scientifically meaningful probability reporting.
- Choose a threshold on validation data and freeze it before test evaluation.
- Document class imbalance and avoid relying on accuracy alone.

## Model Artifacts

- Do not assume `stable_model.pkl`, `lung_cancer_model.pkl`, `power_transformer.pkl`, or `stable_scaler.pkl` is compatible with the new schema.
- Verify estimator type, feature count, feature names, preprocessing, package version, and label mapping before reuse.
- Prefer a complete pipeline artifact plus `model_metadata.json`.
- Fall back to separate preprocessing only when explicitly supported and versioned.
- Handle missing and incompatible artifacts with a clear UI error rather than silent fallback.

## Explainability Rules

- Explain model behavior, never causation or clinical diagnosis.
- Use feature names matching the source dataset.
- Clearly label positive/negative contributions and the explanation method.
- Use SHAP only when it is compatible and useful; provide permutation/native fallback.

## Error Handling and Security

- Validate all uploaded CSVs and form inputs.
- Avoid raw exception messages containing patient data in the UI.
- Limit batch uploads and file sizes appropriately.
- Store only anonymized or session-based history records by default.
- Do not store names or identifiers from uploaded files.
- Use safe pickle loading; never load untrusted uploaded files as Python objects.
- No secrets in source or repository files.

## UI/UX Consistency

- Pure white primary background, soft off-white secondary background, dark slate text, teal primary accent.
- Light borders and restrained card styles.
- Clear page purpose, metric labels, plot titles, and units.
- Real values only; no mock statistics or generated performance values.
- Every prediction includes an educational and research-use disclaimer.
- Preserve keyboard accessibility, text alternatives, and mobile responsiveness.

## Testing

- Add tests under `tests/` for data validation, preprocessing, metrics, prediction, serialization, and app smoke behavior.
- Test unseen categories, shape mismatch, target mapping, ID leakage, threshold behavior, and missing models.
- Use test datasets derived from the supplied schema, not fabricated production metrics.

## Deployment

- Maintain a clean `requirements.txt`.
- Pin direct dependencies and compatible versions.
- Keep entry point and paths suitable for Streamlit Community Cloud.
- Avoid unnecessary heavyweight dependencies.
- Add setup and deployment documentation.
- Confirm startup without training work and without bundled secrets.
