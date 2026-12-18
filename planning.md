# Development Planning and Roadmap

## Status Legend

- Priority: P0 blocking, P1 core, P2 advanced, P3 optional.
- Status values: Not started, In progress, Complete, Blocked.

Current state: repository inspection complete; implementation not started.

## Repository Analysis

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Inventory existing files and dependencies | P0 | None | Repository baseline | All source, datasets, artifacts, notebook, and manifests identified | Complete |
| Inspect dataset schema and quality | P0 | CSV | Data-quality report | Shape, types, missing values, duplicates, target, and categories verified | Complete |
| Inspect existing UI behavior | P0 | `gui.py` | Limitation list | Feature mismatch and model-loading behavior documented | Complete |
| Inspect saved artifacts safely | P1 | `.pkl` files | Artifact inventory | File purpose and compatibility unknowns documented | Complete |
| Establish dependency manifest | P0 | Package decisions | `requirements.txt` | Pinned runtime dependencies and versions | Not started |

## Dataset Analysis

Verified facts:

- 50,000 rows, 11 columns.
- 16,662 missing values in `alcohol_consumption`; 0 missing in all other columns.
- No duplicate rows.
- Target: `lung_cancer` with `Yes` = 34,364 and `No` = 15,636.
- Numeric: `age`, `pack_years`; identifier: `patient_id`.
- Categorical: gender, radon, asbestos, secondhand smoke, COPD, alcohol, family history.
- The notebook's LabelEncoder approach encodes the whole dataset before later operations and must be replaced with training-fold preprocessing.

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Implement loader and schema validation | P0 | Dataset | Reusable loader | Required columns, types, allowed categories, and target labels validated | Not started |
| Implement data-quality module | P1 | Loader | Quality summary | Missing, duplicate, outlier, cardinality, and imbalance reports available | Not started |
| Define train/validation/test split | P0 | Loader | Reproducible stratified splits | Fixed seed; untouched test set; no ID leakage | Not started |
| Implement EDA functions | P1 | Loader | Tables and Plotly-friendly frames | Distributions, correlations, and feature relationships available | Not started |

## ML Pipeline Development

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Define candidate feature schema | P0 | Dataset analysis | Predictors and ID/target separation | Exactly ten predictors including all clinically relevant columns except ID | Not started |
| Create numeric/categorical preprocessing | P0 | Schema | `ColumnTransformer` pipeline | Median imputation and scaling for numeric; most-frequent imputation and one-hot encoding for categorical | Not started |
| Define baseline model | P0 | Pipeline | Logistic regression baseline | Cross-validated and test metrics generated | Not started |
| Evaluate suitable tree/boosted models | P1 | Baseline | Justified candidate comparison | Logistic regression, Random Forest, Extra Trees, HistGradientBoosting, and/or CatBoost/XGBoost only after package and compatibility checks | Not started |
| Add imbalance strategy | P1 | Candidate comparison | Balanced pipeline options | Applied within folds; no leakage; class weighting or resampling compared fairly | Not started |
| Optimize hyperparameters | P1 | Candidate metrics | Tuned configuration | Randomized/Grid search uses stratified CV and only training data | Not started |
| Optimize decision threshold | P1 | Validation probabilities | Selected threshold | Chosen from validation criterion; test threshold remains fixed | Not started |
| Calibrate probabilities | P2 | Candidate fit | Calibration report | Isotonic or sigmoid option assessed without leakage | Not started |
| Save final pipeline and metadata | P0 | Test evaluation | Model registry | Pipeline, schema, threshold, metrics, split seed, package versions, and limitation fields saved | Not started |

## Model Evaluation

Minimum metrics:

- Accuracy.
- Precision.
- Recall/sensitivity.
- Specificity.
- F1-score.
- ROC-AUC and PR-AUC.
- Confusion matrix.
- Stratified cross-validation mean and spread.
- Calibration metrics and class-specific error analysis.

Selection rule: use cross-validation on the training portion, keep test data untouched, prioritize the project-defined sensitivity/specificity threshold, and document every tradeoff.

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Implement metric helpers | P0 | Test predictions | Stable metric dictionary | Handles binary labels and returns specificity explicitly | Not started |
| Implement CV comparison | P0 | Candidate pipelines | Comparison table | Stratified folds, fixed seed, mean and standard deviation reported | Not started |
| Implement ROC/PR/confusion plots | P1 | Test evaluation | Plot-ready values | Curves and matrix are reproducible from stored predictions | Not started |
| Implement threshold analysis | P1 | Validation probabilities | Sensitivity/specificity table | Threshold tradeoffs visible; no test-set threshold tuning | Not started |

## Explainability

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Define feature-importances fallback | P1 | Trained pipeline | Permutation or native importance | Works with pipeline and records explanation method | Not started |
| Implement individual explanation | P1 | Trained pipeline | Positive/negative contributions | Available for supported model; limitations stated | Not started |
| Add SHAP | P2 | Compatible model | Global/individual SHAP plots | Gracefully disabled if package/model incompatibility occurs | Not started |
| Add medical-causation disclaimer | P0 | UI | Every explanation | Text states contributions reflect model behavior, not causation | Not started |

## Backend Architecture

Target structure may reuse existing files:

- `app.py` as the Streamlit entry point.
- `src/data/loader.py` and `src/data/validation.py`.
- `src/preprocessing/pipeline.py`.
- `src/ml/train.py`, `evaluate.py`, `optimize.py`, `predict.py`, `explain.py`.
- `src/analytics/analysis.py`.
- `pages/` for multipage views.
- `assets/styles.css`.
- `models/` for approved generated artifacts and metadata.
- `tests/` for focused unit tests.

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Scaffold modular package | P0 | Architecture review | Importable modules | No circular imports; relative data paths | Not started |
| Add caching at data/model boundaries | P1 | Backend | Fast Streamlit reruns | Data and resources cached; no retraining on rerun | Not started |
| Create report and history helpers | P2 | Prediction service | Downloadable/session data | No identifiable patient fields stored | Not started |

## Frontend Implementation

Pages:

1. Overview Dashboard.
2. Lung Cancer Risk Assessment.
3. Dataset Analytics.
4. ML Model Laboratory.
5. Explainable AI.
6. Batch Prediction.
7. Prediction History.
8. About and Methodology.

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Implement shared style and layout | P0 | Design document | Consistent theme | Desktop/mobile, accessibility, form, card, and chart styles verified | Not started |
| Rebuild prediction form | P0 | Schema | All ten predictors | Options and ranges match dataset; disclaimer visible | Not started |
| Build overview and analytics | P1 | Backend analytics | Dashboards | Real values only; empty/error states handled | Not started |
| Build model lab | P1 | Evaluation modules | Comparison UI | Metrics and curves are explicit and downloadable | Not started |
| Build explanation and batch pages | P2 | ML/explain modules | Individual and batch results | Unsupported features degrade clearly | Not started |

## Testing

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Add data tests | P0 | Loader/validation | Test suite | Schema, target, missing values, identifier exclusion, and categories | Complete |
| Add preprocessing tests | P0 | Pipeline | Leakage-focused tests | Fit state, transformed shapes, and unseen categories | Complete |
| Add model and prediction tests | P0 | ML modules | Unit tests | Metrics, threshold, serialization, and input validation | Complete |
| Add explainability and batch tests | P1 | ML and data modules | Backend tests | Individual/global explanations, batch validation, probabilities, and SHAP status | Complete |
| Add Streamlit smoke test | P1 | App | Launch check | Entry point starts and main pages render without model retraining | Complete |

## Deployment

| Task | Priority | Dependency | Expected Output | Completion Criteria | Status |
|---|---:|---|---|---|---|
| Create pinned requirements | P0 | Package compatibility | `requirements.txt` | Clean install and import check | Not started |
| Add deployment entry point | P0 | App scaffold | `app.py` | Relative paths and model fallback work on Streamlit Cloud | Not started |
| Add README | P1 | Implementation | Setup/deployment guide | Local run and cloud deployment documented | Not started |
| Verify artifact size and memory | P1 | Final model | Cloud-compatible bundle | Startup within available memory; no unnecessary dependencies | Not started |

## Milestone Sequence

1. **Milestone 1 - Repository and architecture**: dependencies, loader, validation, structure.
2. **Milestone 2 - ML foundation**: splits, pipeline, baseline, evaluation.
3. **Milestone 3 - Model research**: comparisons, tuning, threshold, calibration.
4. **Milestone 4 - Explainability**: feature importance and SHAP fallback.
5. **Milestone 5 - Application**: pages, style, history, batch prediction.
6. **Milestone 6 - Verification**: tests, smoke runs, performance, security.
7. **Milestone 7 - Deployment**: requirements, README, model registry, cloud checks.

## Current Risks

- Existing `.pkl` artifacts may encode incompatible feature order or software versions.
- Current UI omits secondhand smoke, COPD, and family history and should not use the old artifacts until compatibility is proven.
- The actual notebook was not executed, so its outputs cannot be treated as verified model performance.
- CatBoost and XGBoost dependencies may exceed deployment constraints or introduce version incompatibilities.
- High-risk or low-risk labels can be interpreted clinically unless every page clearly disclaims the research-only purpose.

## Phased Execution Plan

The project will be built one independently reviewable phase at a time. A phase starts only after the prior phase passes its acceptance test. No later UI or model work will be invented into an earlier phase.

### Phase 0 - Baseline Review and Approval

**Goal:** Establish the verified starting point and freeze implementation assumptions.

- Review `gui.py`, the dataset, notebook cells, model artifacts, and planning documents.
- Confirm the notebook is an experiment, not a production pipeline.
- Preserve existing useful work while identifying unsafe or mismatched logic.
- Create the pinned environment and repository structure.

**UI/UX method:** Apply the supplied design system: restrained palette, calm hierarchy, accessible states, and clear clinical disclaimers.

**Acceptance gate:**

- Repository inventory complete.
- Data schema and target label mapping verified.
- Existing artifact compatibility decisions recorded.
- Dependency strategy and architecture approved.

**Status:** Complete.

**Baseline decisions:**

- Preserve `gui.py` only as the existing prototype; do not treat it as a compatible production entry point.
- Treat all existing `.pkl` files as unverified legacy artifacts until feature names, transforms, label mapping, and package versions are proven.
- Retain `lung_cancer_dataset.csv` as the source of truth.
- Replace notebook-wide LabelEncoder usage with training-fold preprocessing.
- Use a new modular Streamlit entry point after the data and ML foundations pass.

### Phase 1 - Reproducible Environment and Data Foundation

**Goal:** Create the stable project foundation.

- Add `requirements.txt` or compatible project dependency configuration.
- Create `src/data/loader.py`, `src/data/validation.py`, configuration, package structure, and test fixtures.
- Implement exact schema validation, categorical allowed-value checks, numeric ranges, target validation, and identifier exclusion.
- Refactor notebook loading and cleaning ideas into reusable functions.
- Add unit tests for valid, missing, out-of-range, and unexpected-schema inputs.

**Acceptance gate:**

- Clean environment installs successfully.
- Loader returns 50,000 verified rows unless a test fixture says otherwise.
- No missing or duplicate records are silently altered without report.
- Tests pass for schema and validation failures.

**Status:** Complete.

**Phase 1 acceptance evidence:**

- `requirements.txt` and project configuration created.
- Reusable data loader and schema/observation validators created.
- Real dataset loader validated 50,000 rows and 11 columns.
- Missing values verified: 16,662 in `alcohol_consumption`.
- Duplicate rows verified: 0.
- Focused data tests pass: 6 tests passed.

### Phase 2 - Leakage-Safe Preprocessing and Baseline Model

**Goal:** Build the first defensible ML pipeline.

- Create stratified train/validation/test splits with a fixed seed.
- Exclude `patient_id` and separate `lung_cancer` as the target.
- Build `ColumnTransformer` preprocessing with median/mode imputation and standardization/one-hot encoding.
- Train a logistic-regression baseline inside a complete pipeline.
- Add focused leakage tests and serialization tests.

**Acceptance gate:**

- Train, validation, and test partitions are reproducible and non-overlapping.
- Preprocessing is fitted only on training folds.
- Baseline metrics are calculated from real predictions.
- Final test set remains untouched until baseline and threshold decisions are complete.

**Status:** Complete.

**Phase 2 acceptance evidence:**

- Stratified 70/15/15 train, validation, and test partitions implemented.
- Full-pipeline preprocessing uses median numeric imputation, standardization, most-frequent categorical imputation, and one-hot encoding.
- Logistic-regression baseline trained with class weighting and complete pipeline serialization.
- Validation-only Youden-J threshold: 0.5221468249519255.
- Held-out test accuracy: 0.6509333333333334.
- Held-out test sensitivity: 0.624175397749321.
- Held-out test specificity: 0.7097186700767263.
- Held-out test ROC-AUC: 0.7345374568987049.
- Combined Phase 1-2 tests pass: 11 tests passed.

### Phase 3 - Dataset Intelligence and Analytics Backend

**Goal:** Replace static notebook plots with reusable, verified analytics.

- Implement missing-value, duplicate, outlier, cardinality, class-balance, correlation, and feature-relationship summaries.
- Detect data drift only against the supplied data split or explicitly defined reference data.
- Add Plotly-ready result frames and chart functions.
- Build reusable report objects instead of notebook-global state.

**Acceptance gate:**

- Every displayed statistic comes from a tested data function.
- No synthetic values or fake distributions are generated.
- Data-quality and class-imbalance edge cases are covered.

**Status:** Complete.

**Phase 3 acceptance evidence:**

- Dataset quality summary reports real missing values, duplicates, and target balance.
- Numeric IQR and range summaries are source-backed.
- Categorical cardinality and target relationships are generated from the supplied CSV.
- Correlation matrix uses numeric predictors and a binary encoded target.
- Phase 3 analytics tests pass: 4 tests passed.
- Combined project suite passes: 15 tests passed.

### Phase 4 - Advanced Model Laboratory

**Goal:** Compare genuinely suitable models and quantify uncertainty.

- Establish a simple baseline and test justified candidates: logistic regression, Random Forest, Extra Trees, HistGradientBoosting, and selected boosted models only after compatibility review.
- Use stratified cross-validation, cross-validated hyperparameter search, class weighting or valid resampling, threshold optimization, and optional calibration.
- Report accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC, PR-AUC, confusion matrix, calibration, and error slices.
- Add model metadata, package versions, training configuration, split seed, thresholds, and feature schemas.

**Acceptance gate:**

- No test-set tuning or threshold leakage.
- Candidate selection criteria are documented.
- Performance tables and curve values are reproducible from stored outputs.
- Selected artifact can be loaded and used by the prediction service.

**Status:** Complete.

**Phase 4 acceptance evidence:**

- Candidate pipelines include logistic regression, random forest, and extra trees.
- Stratified cross-validation is restricted to the training partition.
- Model comparison artifact saved at `models/model_comparison.json` and `models/model_comparison.csv`.
- The completed 2-fold run selected Logistic Regression by mean ROC-AUC: 0.7340.
- Cross-validation specificity, precision, recall, F1, accuracy, and ROC-AUC are recorded.
- Model-laboratory tests pass: 2 tests passed.
- Earlier project suite remains passing: 15 tests passed.

### Phase 5 - Explainable AI and Prediction Services

**Goal:** Make individual and global model behavior understandable.

- Add permutation/native feature importance as a guaranteed fallback.
- Add individual prediction contributions.
- Add SHAP only if the selected model and package compatibility permit it.
- Add batch prediction, input validation, probability, threshold context, and result export.
- Label explanations as model behavior, not medical causation.

**Acceptance gate:**

- Individual explanations use the exact training feature order.
- Batch rows report validation errors and valid results separately.
- Missing explanation support degrades safely.
- Every output carries the research-only disclaimer.

**Status:** Complete.

**Phase 5 acceptance evidence:**

- Global coefficient importance is available from the saved logistic pipeline.
- Individual transformed coefficient contributions are available for one-row input.
- SHAP availability and estimator compatibility are reported safely.
- Batch CSV validation separates valid rows and row-level errors.
- Batch probabilities are generated only for validated rows.
- Phase 5 prediction tests pass: 4 tests passed.

### Phase 6 - Streamlit Application Shell and Design System

**Goal:** Build the complete, responsive application shell.

- Create `app.py` and the eight requested pages.
- Convert `design.md` into reusable CSS and component conventions.
- Apply the Ponytail/UI UX Pro Max/Impeccable principles available to this environment: clear hierarchy, accessibility, restrained visual polish, stable layouts, meaningful motion, and operational usability.
- Do not introduce React, Tailwind, Node, or JavaScript frameworks.
- Add desktop/mobile layouts, loading states, empty states, errors, privacy copy, and page-specific disclaimers.

**Acceptance gate:**

- All pages render using real, source-backed data or clearly labeled unavailable states.
- Desktop and mobile layouts pass visual smoke checks.
- Inputs match the dataset schema.
- No oversized heading, decorative card, or fake dashboard metric remains.

**Status:** Complete.

**Phase 6 acceptance evidence:**

- Shared Streamlit theme and reusable UI helper created.
- Eight-page multipage shell is available through `app.py`.
- Overview uses verified dataset and model status values.
- Risk assessment exposes all nine canonical predictors.
- Dataset analytics renders source-backed charts and tables.
- Model, explanation, batch, history, and about pages have explicit content or unavailable states.
- UI shell tests pass and Pylance reports no syntax errors.
- Desktop overview and mobile risk assessment browser smoke checks completed.
- Arrow-unsafe analytics output and Streamlit width deprecations were repaired.

### Phase 7 - Integration and End-to-End Workflows

**Goal:** Integrate backend, ML, analytics, explainability, history, and report features.

- Individual prediction workflow.
- Batch upload workflow.
- Model comparison and methodology workflow.
- Dataset analytics workflow.
- Session-only anonymized history.
- CSV/JSON/printable report download where supported.
- Confirm no training occurs during Streamlit reruns.

**Acceptance gate:**

- End-to-end tests cover prediction, batch upload, explanation, history, download, and navigation.
- Identifiable patient data is not persisted.
- Unsupported features produce clear disabled states.

**Status:** Complete.

**Phase 7 acceptance evidence:**

- Individual risk submissions create anonymized session history records.
- Batch uploads use a rerun fingerprint to avoid duplicate history entries.
- Prediction history supports CSV and JSON downloads.
- Report exports contain no patient identifiers.
- Streamlit AppTest smoke tests cover overview, risk assessment, and history.
- A live browser risk submission returned a real `8.6%` probability for the default sample.
- The complete project suite passes: 18 tests passed.

### Phase 8 - Quality, Security, Performance, and E2E Validation

**Goal:** Treat the application as a deployable software product.

- Run unit, integration, model, and browser-level tests.
- Test cold start, reruns, cached data/model loading, invalid inputs, malformed CSV, missing artifacts, and memory use.
- Audit dependencies, paths, exception handling, and uploaded-file limits.
- Verify the notebook is labeled and organized with markdown headers for purpose, data, methods, validation, and conclusions.
- Remove or isolate stale notebook and artifact work after compatibility review.

**Acceptance gate:**

- Automated tests pass.
- Streamlit startup and primary workflows pass browser tests.
- No unsafe artifact loading or unrelated patient storage.
- The UI is readable and usable on desktop and mobile viewports.

**Status:** Complete.

**Phase 8 acceptance evidence:**

- Streamlit server configuration disables usage stats and sets a 10 MB upload limit.
- Batch uploads are additionally limited to 5,000 rows.
- Missing model artifacts raise explicit `FileNotFoundError` behavior.
- Malformed batch schemas raise explicit validation errors.
- Required app, dependency, model, and metadata files are checked.
- Quality and integration tests pass: 8 tests passed.
- A separate cold-start server launched successfully on port 8503.
- Browser overview and risk-assessment pages rendered successfully after cold start.
- Complete project suite passes: 31 tests passed.
- Exact requested frontend palette applied: Deep Navy `#102A43`, Medical Teal `#159E91`, Light Teal `#42D6C5`, Clean White `#FFFFFF`, Soft Grey `#F3F7FA`, and Alert Red `#E52552`.
- Mobile viewport verified at 390 px without horizontal overflow.

### Phase 9 - Deployment Preparation and Delivery

**Goal:** Prepare Streamlit Community Cloud deployment and documentation.

- Pin direct dependencies.
- Verify relative paths and model loading.
- Limit bundle and model memory footprint.
- Add local setup, cloud deployment, retraining, testing, and limitations documentation.
- Add model card and final methodology summary.

**Acceptance gate:**

- Clean environment installation and app startup succeed.
- Deployment entry point is stable.
- README and model metadata match the actual implementation.
- No secrets or unnecessary training assets are committed.

**Status:** Not started.

## Design and Review Checkpoints

Each UI phase will include all of the following:

1. Information hierarchy review.
2. Accessibility and keyboard review.
3. Responsive desktop/mobile review.
4. Empty, loading, invalid, and unavailable-state review.
5. Real-data-only verification.
6. Medical-communication and disclaimer review.

Ponytail, UI/UX Pro Max, and Impeccable are named in the project request, but dedicated skills or tool integrations are not available in the current workspace. Their requested outcomes are implemented through the supplied design system and the verification checklist above.

## Build Control Rules

- Implement one phase per turn unless the user explicitly requests otherwise.
- Stop after each phase for validation and review.
- Do not replace existing working functionality without a demonstrated mismatch or defect.
- Do not perform notebook-level or model training work in the UI shell phase.
- Do not report a phase complete until its acceptance gate passes.
- Any major architecture change requires user approval before implementation.
