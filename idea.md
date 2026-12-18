# Lung Cancer Risk Prediction Platform

## Project Vision

Build a professional, modular lung cancer risk analysis platform that combines a verified machine-learning pipeline, dataset intelligence, model evaluation, explainable AI, and a calm patient-oriented Streamlit interface. The application is an educational and research tool. It must not present predictions as a diagnosis or replace professional medical assessment.

## Problem Statement

The existing project provides a basic Streamlit form and saved model artifacts, but it does not provide a complete, reproducible, dataset-grounded ML workflow. The current form exposes only age, gender, pack-years, alcohol use, radon exposure, and asbestos exposure, while the source dataset contains nine additional feature inputs after excluding the identifier and target. The UI and model pipeline also lack clear provenance, validation, evaluation, explainability, history, and limitation reporting.

## Objectives

- Preserve useful existing Streamlit and notebook work while correcting feature and artifact mismatch.
- Build leakage-safe preprocessing and training pipelines.
- Compare justified classification algorithms using stratified validation.
- Retain a final untouched test set for unbiased reporting.
- Optimize for sensitivity, specificity, calibration, and clinically relevant error tradeoffs in addition to accuracy.
- Provide local, individual, global, batch, and dataset explanations.
- Add reproducible model metadata and safely load compatible artifacts.
- Deliver a responsive, accessible Streamlit interface.

## Existing System Limitations

- `gui.py` loads `stable_model.pkl` and `stable_scaler.pkl` at import time without metadata or compatibility checks.
- The UI sends a six-column NumPy array, while the dataset has ten predictor columns plus `patient_id` and `lung_cancer`.
- The dataset identifier `patient_id` must not be used as a predictive feature.
- The application does not separate training, validation, test evaluation, or threshold selection.
- The hard-coded 0.75 threshold is not justified by test-set or cross-validated error analysis.
- There is no missing-input validation, calibration, confusion matrix, sensitivity/specificity report, or explainability.
- The notebook contains analysis code but has no executed artifacts or reproducible pipeline output.
- No dependency manifest or tests are present.
- The project environment is currently missing Pandas, Streamlit, Scikit-learn, and Joblib.

## Verified Repository Baseline

- Dataset: `lung_cancer_dataset.csv`
- Shape: 50,000 rows and 11 columns.
- Predictors include age, gender, pack-years, radon exposure, asbestos exposure, secondhand-smoke exposure, COPD diagnosis, alcohol consumption, and family history.
- Identifier: `patient_id`.
- Target: `lung_cancer`, binary values `Yes` and `No`.
- Missing values: 16,662 in `alcohol_consumption`; 0 in all other columns.
- Duplicate records: 0 exact duplicate rows.
- Class distribution: `Yes` 34,364 (68.73%), `No` 15,636 (31.27%).
- Numeric ranges observed: age 18-100 and pack-years approximately 0.003-99.999.
- Categorical values are limited and finite as documented in `planning.md`.
- Existing files: `gui.py`, notebook, CSV, CatBoost artifact, XGBoost-related artifact, PowerTransformer, and StandardScaler.

## Proposed Advanced Solution

Use a layered architecture: data loader and validation, preprocessing pipeline, training and evaluation modules, model registry, prediction service, analytics, explanation service, and Streamlit pages. Fit preprocessing only on training folds. Store complete pipeline and metadata, or regenerate a validated pipeline from the training configuration.

## Target Users

- Data science students and researchers.
- ML practitioners studying tabular clinical-risk modeling.
- Public-health educators.
- Project reviewers and developers.
- Individual users seeking a clearly labeled educational risk estimate.

## Core Features

- Verified dataset overview and quality analysis.
- Interactive individual prediction form.
- Batch CSV prediction.
- Model comparison and evaluation.
- Global and individual explainability.
- Threshold and calibration analysis.
- Session-only anonymized prediction history.
- Downloadable reports.
- Methodology, limitations, and data-source documentation.

## Advanced ML Features

- Scikit-learn `Pipeline` and `ColumnTransformer`.
- Stratified train/validation/test separation.
- Baseline and candidate models selected from the observed data size and feature types.
- Cross-validation and hyperparameter tuning.
- Decision-threshold optimization on validation data only.
- Calibration evaluation and class-imbalance handling where justified.
- Permutation importance and SHAP when compatible.
- Model, preprocessing, metrics, feature schema, training configuration, and package-version metadata.

## Unique Selling Points

- Research-oriented transparency instead of diagnosis-oriented presentation.
- Real model comparisons rather than arbitrary dashboard statistics.
- Explicit data-quality and provenance reporting.
- Sensitivity-first and specificity-aware model selection.
- Reproducible, retrainable, and safely loadable pipeline.

## Technical Feasibility

A 50,000-row mixed categorical/numeric binary dataset is suitable for logistic regression, tree ensembles, gradient boosting, SVM, KNN, and selected boosted models. Streamlit deployment is feasible if dependencies are pinned and model size/memory usage are controlled. CatBoost or XGBoost may be evaluated only if their packages are justified and compatible with Streamlit Community Cloud.

## Scope and Limitations

- Uses a single supplied dataset without external clinical validation.
- No real-time electronic-health-record integration.
- No claim of diagnostic validity, calibration to a specific population, or clinical deployment readiness.
- No storage of identifying patient data by default.
- Results may be affected by dataset construction, representation, missing population coverage, and label quality.

## Future Possibilities

- External or prospective validation.
- Uncertainty intervals and probability calibration.
- Fairness and subgroup performance analysis.
- Data drift monitoring.
- Federated or privacy-preserving model updates.
- Clinician-readable report templates.
- Federated external data integration if governance permits.
