from fastapi.testclient import TestClient

from app.data_gen import ThresholdConfig, evaluate_thresholds, generate_ess_data, generate_hss_data
from app.main import app
from app.pii_redactor import PII_FIELDS, deidentify_record


client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_ess_synthetic_data_and_prediction():
    df = generate_ess_data(num_days=30, seed=7)
    assert len(df) == 30 * 5 * 3
    assert {"flower_type", "hub", "prev_day_sales", "prev_day_wastage", "actual_demand"}.issubset(df.columns)

    summary = client.get("/api/ess/summary").json()
    assert summary["metrics"]["model_name"] == "Linear Regression (Ridge)"
    assert summary["metrics"]["r2"] > 0.7

    pred = client.post(
        "/api/ess/predict",
        json={
            "flower_type": "Red Rose",
            "hub": "Central Hub",
            "day_of_week": 5,
            "month": 2,
            "is_special_event": 1,
            "avg_temp_c": 21.0,
            "prev_day_sales": 240,
            "rolling_7d_avg_sales": 230.0,
            "prev_day_wastage": 20,
            "safety_buffer_pct": 10.0,
        },
    )
    assert pred.status_code == 200
    data = pred.json()
    assert data["predicted_demand"] > 0
    assert data["recommended_po_qty"] >= data["predicted_demand"]
    assert len(data["forecast_7d"]) == 7


def test_hss_pii_removal_and_redaction():
    df = generate_hss_data(num_records=200, seed=7)
    assert len(df) == 200
    assert "anon_patient_id" in df.columns
    assert "patient_id" not in df.columns
    for pii_col in PII_FIELDS:
        assert pii_col not in df.columns

    raw = {
        "patient_id": "PAT-1001",
        "patient_name": "Maya Patel",
        "dob": "1968-05-14",
        "phone": "555-234-8899",
        "email": "maya.patel@example.com",
        "ssn": "123-45-6789",
        "clinical_note": "Patient Maya Patel, DOB 1968-05-14, phone 555-234-8899: SpO2 91%.",
        "spo2": 91.0,
    }
    cleaned = deidentify_record(raw)
    assert cleaned["anon_patient_id"].startswith("ANON-")
    assert "Maya Patel" not in cleaned["clinical_note"]
    assert "555-234-8899" not in cleaned["clinical_note"]
    assert "1968-05-14" not in cleaned["clinical_note"]
    assert "patient_name" not in cleaned

    redact_res = client.post(
        "/api/hss/redact",
        json={"text": raw["clinical_note"], "use_gemini": False},
    )
    assert redact_res.status_code == 200
    assert "[REDACTED_NAME]" in redact_res.json()["redacted_text"]
    assert "[REDACTED_PHONE]" in redact_res.json()["redacted_text"]


def test_hss_composite_thresholds_and_prediction():
    cfg = ThresholdConfig()
    risk, rules = evaluate_thresholds(
        {
            "spo2": 91.5,
            "systolic_bp": 155,
            "diastolic_bp": 95,
            "heart_rate": 88,
            "resp_rate": 18,
            "temperature_c": 37.0,
            "age": 60,
        },
        cfg,
    )
    assert risk == "High"
    assert any("Composite" in r for r in rules)

    res = client.post(
        "/api/hss/predict",
        json={
            "spo2": 88.5,
            "systolic_bp": 168,
            "diastolic_bp": 102,
            "heart_rate": 122,
            "resp_rate": 27,
            "temperature_c": 38.9,
            "age": 70,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["combined_risk_level"] == "High"
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.02


def test_hss_threshold_update_and_retrain():
    res = client.post(
        "/api/hss/thresholds",
        json={
            "thresholds": {
                "high_spo2_max": 91.0,
                "combo_spo2_max": 94.0,
                "combo_sbp_min": 145.0,
                "high_sbp_min": 160.0,
                "high_hr_min": 110.0,
                "high_rr_min": 25.0,
                "high_temp_min": 38.3,
                "med_spo2_max": 95.0,
                "med_sbp_min": 135.0,
                "med_hr_min": 95.0,
                "med_temp_min": 37.6,
                "med_rr_min": 21.0,
            },
            "retrain": True,
        },
    )
    assert res.status_code == 200
    assert res.json()["metrics"]["model_name"] == "Logistic Regression"
    assert res.json()["metrics"]["accuracy"] > 0.80
