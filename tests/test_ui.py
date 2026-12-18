from pathlib import Path


def test_application_shell_and_required_pages_exist():
    root = Path(".")

    assert (root / "app.py").exists()
    assert (root / "assets" / "styles.css").exists()

    expected_pages = {
        "1_Risk_Assessment.py",
        "2_Dataset_Analytics.py",
        "3_Model_Lab.py",
        "4_Explainable_AI.py",
        "5_Batch_Prediction.py",
        "6_Prediction_History.py",
        "7_About.py",
    }
    pages = {path.name for path in (root / "pages").glob("*.py")}

    assert expected_pages.issubset(pages)


def test_design_disclaimer_text_exists():
    ui_source = (Path("src") / "ui.py").read_text(encoding="utf-8")

    assert "Educational and research use only" in ui_source
    assert "not a medical diagnosis" in ui_source
