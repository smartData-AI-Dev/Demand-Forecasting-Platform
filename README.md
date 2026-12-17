# ESS & HSS Demand Forecasting Platform

A lightweight Demand Forecasting, Patient Risk Assessment, and PII De-identification platform built with **FastAPI**, **scikit-learn (Linear & Logistic Regression)**, **synthetic data generators**, and an interactive **Web UI**.

## Use Cases
1. **ESS — Flower POs**: Forecasts daily flower demand and recommended Purchase Order (PO) quantities using synthetic sales, wastage, seasonality, temperature, and event-spike data (`Ridge` Linear Regression).
2. **HSS — Patient Risk Level & PII Removal**:
   - Strips & redacts patient PII (`patient_name`, `dob`, `phone`, `email`, `ssn`, hashed `anon_patient_id`, and redacted `clinical_note`) using deterministic regex or optional **Gemini LLM** (`GEMINI_API_KEY`).
   - Classifies patient risk (`Low`, `Medium`, `High`) from de-identified device readings (`SpO2`, `Systolic/Diastolic BP`, `Heart Rate`, `Resp Rate`, `Temperature`, `Age`) using **Logistic Regression** and a configurable **Composite Multi-Reading Threshold Engine** (e.g., `SpO2 < 93% AND Systolic BP >= 150`).

## Quick Start

```bash
# Activate the virtual environment
source .venv/bin/activate

# Run tests
pytest -v

# Start the web server
uvicorn app.main:app --reload --port 8000
```

Then open http://localhost:8000 in your browser.
