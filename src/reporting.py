import json
from datetime import datetime, timezone
from typing import Dict, Iterable

import pandas as pd


def create_session_record(probability: float, threshold: float, model_name: str = "logistic_baseline") -> Dict:
    """Create an anonymized session prediction record."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record_id = f"LRP-{timestamp.replace('-', '').replace(':', '')[:18]}"
    return {
        "record_id": record_id,
        "timestamp_utc": timestamp,
        "model": model_name,
        "estimated_probability": round(float(probability), 6),
        "status": "Elevated estimated likelihood" if probability >= threshold else "Lower estimated likelihood",
        "threshold": round(float(threshold), 6),
    }


def prediction_csv(records: Iterable[Dict]) -> bytes:
    """Serialize anonymized prediction records to CSV bytes."""
    frame = pd.DataFrame(list(records))
    return frame.to_csv(index=False).encode("utf-8")


def prediction_json(records: Iterable[Dict]) -> bytes:
    """Serialize anonymized prediction records to JSON bytes."""
    payload = {
        "disclaimer": "Educational and research use only; not a medical diagnosis.",
        "records": list(records),
    }
    return json.dumps(payload, indent=2).encode("utf-8")
