from pathlib import Path

import pandas as pd

from config import DATASET_PATH
from src.data.validation import validate_dataset


def load_dataset(path: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Load the source CSV and return a validated dataframe."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    frame = pd.read_csv(dataset_path)
    validate_dataset(frame)
    return frame


def load_dataset_quality(path: str | Path = DATASET_PATH) -> dict:
    """Load data and return the validated data-quality summary."""
    frame = load_dataset(path)
    summary = validate_dataset(frame)
    summary["path"] = str(Path(path))
    return summary
