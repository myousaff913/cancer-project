from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.reporting import create_session_record, prediction_csv, prediction_json


def test_session_record_contains_no_patient_identity_fields():
    record = create_session_record(0.215751, 0.5221468249519255)

    assert record["status"] == "Lower estimated likelihood"
    assert record["estimated_probability"] == 0.215751
    assert "patient_id" not in record
    assert "name" not in record


def test_report_exports_are_machine_readable():
    records = [create_session_record(0.715, 0.5221468249519255)]

    csv_bytes = prediction_csv(records)
    json_bytes = prediction_json(records)

    assert b"record_id" in csv_bytes
    assert b"Elevated estimated likelihood" in csv_bytes
    assert b"Educational and research use only" in json_bytes


def test_streamlit_overview_smoke():
    app = AppTest.from_file(str(Path("app.py"))).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "LungCare AI"


def test_streamlit_risk_assessment_smoke():
    app = AppTest.from_file(str(Path("pages") / "1_Risk_Assessment.py")).run(timeout=30)

    assert not app.exception
    assert any("Lung Cancer Prediction" in markdown.value for markdown in app.markdown)


def test_streamlit_history_empty_state():
    app = AppTest.from_file(str(Path("pages") / "6_Prediction_History.py")).run(timeout=30)

    assert not app.exception
    assert any("No predictions" in info.value for info in app.info)
