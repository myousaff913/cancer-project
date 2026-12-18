from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "lung_cancer_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
TARGET_COLUMN = "lung_cancer"
ID_COLUMN = "patient_id"

PREDICTOR_COLUMNS = (
    "age",
    "gender",
    "pack_years",
    "radon_exposure",
    "asbestos_exposure",
    "secondhand_smoke_exposure",
    "copd_diagnosis",
    "alcohol_consumption",
    "family_history",
)

NUMERIC_COLUMNS = ("age", "pack_years")
CATEGORICAL_COLUMNS = tuple(
    column for column in PREDICTOR_COLUMNS if column not in NUMERIC_COLUMNS
)

ALLOWED_CATEGORIES = {
    "gender": {"Female", "Male"},
    "radon_exposure": {"Low", "Medium", "High"},
    "asbestos_exposure": {"No", "Yes"},
    "secondhand_smoke_exposure": {"No", "Yes"},
    "copd_diagnosis": {"No", "Yes"},
    "alcohol_consumption": {"None", "Moderate", "Heavy"},
    "family_history": {"No", "Yes"},
}

TARGET_LABELS = {"No", "Yes"}
AGE_MIN = 18
AGE_MAX = 100
PACK_YEARS_MIN = 0.0
PACK_YEARS_MAX = 100.0
