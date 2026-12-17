from __future__ import annotations

from datetime import date, timedelta
from typing import Any
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


FLOWER_CATALOG: dict[str, dict[str, Any]] = {
    "Red Rose": {"base_demand": 220, "shelf_life_days": 5, "unit_price": 2.5},
    "White Lily": {"base_demand": 140, "shelf_life_days": 7, "unit_price": 3.2},
    "Tulip": {"base_demand": 170, "shelf_life_days": 4, "unit_price": 2.1},
    "Orchid": {"base_demand": 95, "shelf_life_days": 10, "unit_price": 5.5},
    "Sunflower": {"base_demand": 150, "shelf_life_days": 6, "unit_price": 1.8},
}

HUBS = ["North Hub", "Central Hub", "South Hub"]
HUB_MULTIPLIER = {"North Hub": 1.0, "Central Hub": 1.25, "South Hub": 0.85}


def generate_ess_data(num_days: int = 180, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic daily flower PO, sales, wastage, and demand data."""
    rng = np.random.default_rng(seed)
    start_date = date.today() - timedelta(days=num_days)
    rows: list[dict[str, Any]] = []

    for flower_type, meta in FLOWER_CATALOG.items():
        for hub in HUBS:
            base = meta["base_demand"] * HUB_MULTIPLIER[hub]
            rolling_sales = base

            for day_idx in range(num_days):
                current_date = start_date + timedelta(days=day_idx)
                dow = current_date.weekday()
                month = current_date.month

                # Weekend & seasonal bump
                weekend_mult = 1.28 if dow in (4, 5, 6) else 1.0
                # Special event spikes (~7% of days, e.g. weddings/holidays)
                is_special_event = int(rng.random() < 0.07)
                event_mult = 1.55 if is_special_event else 1.0
                seasonal_mult = 1.0 + 0.15 * np.sin(2 * np.pi * (month - 1) / 12.0)

                avg_temp_c = float(np.clip(22.0 + 7.0 * np.sin(2 * np.pi * (day_idx / 365.0)) + rng.normal(0, 2.5), 10.0, 38.0))
                # Higher temp & shorter shelf life increase wastage
                base_waste_rate = np.clip(
                    0.05 + (avg_temp_c - 20.0) * 0.004 + (10 - meta["shelf_life_days"]) * 0.007 + rng.normal(0, 0.02),
                    0.02,
                    0.35,
                )

                expected_demand = base * weekend_mult * event_mult * seasonal_mult
                # Slight drag if previous wastage was high (over-ordering / quality perception)
                prev_day_sales = int(max(20, rolling_sales + rng.normal(0, base * 0.08)))
                prev_day_wastage = int(max(1, round(prev_day_sales * base_waste_rate)))
                wastage_rate = round(prev_day_wastage / max(1, prev_day_sales + prev_day_wastage), 4)

                actual_demand = int(
                    max(
                        15,
                        round(
                            0.55 * expected_demand
                            + 0.45 * rolling_sales * weekend_mult * (1.25 if is_special_event else 1.0)
                            - prev_day_wastage * 0.25
                            + rng.normal(0, base * 0.07)
                        ),
                    )
                )

                rows.append(
                    {
                        "date": current_date.isoformat(),
                        "flower_type": flower_type,
                        "hub": hub,
                        "day_of_week": dow,
                        "month": month,
                        "is_special_event": is_special_event,
                        "avg_temp_c": round(avg_temp_c, 1),
                        "prev_day_sales": prev_day_sales,
                        "rolling_7d_avg_sales": round(rolling_sales, 1),
                        "prev_day_wastage": prev_day_wastage,
                        "wastage_rate": wastage_rate,
                        "shelf_life_days": meta["shelf_life_days"],
                        "unit_price": meta["unit_price"],
                        "actual_demand": actual_demand,
                    }
                )

                # Update exponential moving average of sales
                rolling_sales = 0.75 * rolling_sales + 0.25 * actual_demand

    return pd.DataFrame(rows)


class ThresholdConfig(BaseModel):
    """Configurable multi-reading threshold rules for HSS patient risk."""

    # High risk single & composite thresholds
    high_spo2_max: float = Field(90.0, description="High risk if SpO2 < this value")
    combo_spo2_max: float = Field(93.0, description="Composite High risk: SpO2 < this AND Systolic BP >= combo_sbp_min")
    combo_sbp_min: float = Field(150.0, description="Composite High risk: Systolic BP >= this when SpO2 < combo_spo2_max")
    high_sbp_min: float = Field(165.0, description="Composite High risk: Systolic BP >= this AND Heart Rate >= high_hr_min")
    high_hr_min: float = Field(115.0, description="Composite High risk: Heart Rate >= this when Systolic BP >= high_sbp_min")
    high_rr_min: float = Field(26.0, description="Composite High risk: Resp Rate >= this AND Temp >= high_temp_min")
    high_temp_min: float = Field(38.5, description="Composite High risk: Temp >= this when Resp Rate >= high_rr_min")

    # Medium risk thresholds
    med_spo2_max: float = Field(94.0, description="Medium risk if SpO2 < this value")
    med_sbp_min: float = Field(140.0, description="Medium risk if Systolic BP >= this value")
    med_hr_min: float = Field(100.0, description="Composite Medium risk: Heart Rate >= this AND Temp >= med_temp_min")
    med_temp_min: float = Field(37.8, description="Composite Medium risk: Temp >= this when Heart Rate >= med_hr_min")
    med_rr_min: float = Field(22.0, description="Medium risk if Resp Rate >= this value")


RISK_LABELS = ["Low", "Medium", "High"]
RISK_TO_INT = {label: idx for idx, label in enumerate(RISK_LABELS)}
INT_TO_RISK = {idx: label for idx, label in enumerate(RISK_LABELS)}


def evaluate_thresholds(reading: dict[str, float], cfg: ThresholdConfig) -> tuple[str, list[str]]:
    """Evaluate a patient's device readings against composite threshold rules."""
    spo2 = float(reading["spo2"])
    sbp = float(reading["systolic_bp"])
    hr = float(reading["heart_rate"])
    rr = float(reading["resp_rate"])
    temp = float(reading["temperature_c"])

    high_reasons: list[str] = []
    if spo2 < cfg.high_spo2_max:
        high_reasons.append(f"SpO2 ({spo2}%) < {cfg.high_spo2_max}%")
    if spo2 < cfg.combo_spo2_max and sbp >= cfg.combo_sbp_min:
        high_reasons.append(
            f"Composite: SpO2 ({spo2}%) < {cfg.combo_spo2_max}% AND Systolic BP ({sbp}) >= {cfg.combo_sbp_min}"
        )
    if sbp >= cfg.high_sbp_min and hr >= cfg.high_hr_min:
        high_reasons.append(
            f"Composite: Systolic BP ({sbp}) >= {cfg.high_sbp_min} AND Heart Rate ({hr}) >= {cfg.high_hr_min}"
        )
    if rr >= cfg.high_rr_min and temp >= cfg.high_temp_min:
        high_reasons.append(
            f"Composite: Resp Rate ({rr}) >= {cfg.high_rr_min} AND Temp ({temp}°C) >= {cfg.high_temp_min}°C"
        )

    if high_reasons:
        return "High", high_reasons

    med_reasons: list[str] = []
    if spo2 < cfg.med_spo2_max:
        med_reasons.append(f"SpO2 ({spo2}%) < {cfg.med_spo2_max}%")
    if sbp >= cfg.med_sbp_min:
        med_reasons.append(f"Systolic BP ({sbp}) >= {cfg.med_sbp_min}")
    if hr >= cfg.med_hr_min and temp >= cfg.med_temp_min:
        med_reasons.append(
            f"Composite: Heart Rate ({hr}) >= {cfg.med_hr_min} AND Temp ({temp}°C) >= {cfg.med_temp_min}°C"
        )
    if rr >= cfg.med_rr_min:
        med_reasons.append(f"Resp Rate ({rr}) >= {cfg.med_rr_min}")

    if med_reasons:
        return "Medium", med_reasons

    return "Low", ["All device readings within normal thresholds"]


from app.pii_redactor import deidentify_record


FIRST_NAMES = ["Aarav", "Maya", "Liam", "Sofia", "Noah", "Priya", "Ethan", "Zara", "Lucas", "Nadia"]
LAST_NAMES = ["Sharma", "Patel", "Carter", "Kim", "Nguyen", "Brooks", "Garcia", "Reed", "Singh", "Lopez"]


def generate_hss_data(
    num_records: int = 400,
    seed: int = 42,
    threshold_cfg: ThresholdConfig | None = None,
    include_raw_preview: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate synthetic patient device readings, strip/redact PII, and assign risk labels."""
    rng = np.random.default_rng(seed)
    cfg = threshold_cfg or ThresholdConfig()

    # Mix of healthy, moderate, and acute patient profiles so all risk classes are well represented
    profiles = rng.choice(["stable", "moderate", "acute"], size=num_records, p=[0.48, 0.32, 0.20])
    clean_rows: list[dict[str, Any]] = []
    raw_preview: list[dict[str, Any]] = []

    for idx, profile in enumerate(profiles):
        patient_id = f"PAT-{1000 + (idx % 120)}"
        age = int(rng.integers(22, 86))
        full_name = f"{FIRST_NAMES[idx % len(FIRST_NAMES)]} {LAST_NAMES[(idx * 3) % len(LAST_NAMES)]}"
        dob_year = max(1935, date.today().year - age)
        dob = f"{dob_year}-{(idx % 12) + 1:02d}-{(idx % 27) + 1:02d}"
        phone = f"555-{100 + (idx % 899):03d}-{1000 + (idx * 7) % 8999:04d}"
        email = f"{full_name.lower().replace(' ', '.')}@example.com"
        ssn = f"{100 + (idx % 899):03d}-{10 + (idx % 89):02d}-{1000 + (idx * 13) % 8999:04d}"

        if profile == "stable":
            spo2 = float(np.clip(rng.normal(97.5, 1.3), 92.0, 100.0))
            sbp = float(np.clip(rng.normal(118, 11), 90, 145))
            dbp = float(np.clip(sbp * 0.64 + rng.normal(0, 5), 55, 95))
            hr = float(np.clip(rng.normal(75, 10), 50, 105))
            rr = float(np.clip(rng.normal(16, 2.2), 11, 23))
            temp = float(np.clip(rng.normal(36.7, 0.35), 35.8, 37.9))
        elif profile == "moderate":
            spo2 = float(np.clip(rng.normal(93.5, 1.8), 88.0, 99.0))
            sbp = float(np.clip(rng.normal(144, 13), 105, 175))
            dbp = float(np.clip(sbp * 0.62 + rng.normal(0, 6), 65, 110))
            hr = float(np.clip(rng.normal(98, 12), 65, 130))
            rr = float(np.clip(rng.normal(21.5, 3.0), 14, 30))
            temp = float(np.clip(rng.normal(37.7, 0.6), 36.2, 39.2))
        else:
            spo2 = float(np.clip(rng.normal(89.5, 2.6), 78.0, 97.0))
            sbp = float(np.clip(rng.normal(162, 16), 115, 210))
            dbp = float(np.clip(sbp * 0.60 + rng.normal(0, 8), 70, 125))
            hr = float(np.clip(rng.normal(116, 14), 75, 155))
            rr = float(np.clip(rng.normal(26.5, 3.5), 16, 38))
            temp = float(np.clip(rng.normal(38.5, 0.7), 36.5, 40.5))

        reading = {
            "spo2": round(spo2, 1),
            "systolic_bp": round(sbp, 1),
            "diastolic_bp": round(dbp, 1),
            "heart_rate": round(hr, 1),
            "resp_rate": round(rr, 1),
            "temperature_c": round(temp, 1),
            "age": age,
        }
        risk_label, _ = evaluate_thresholds(reading, cfg)

        raw_record = {
            "patient_id": patient_id,
            "patient_name": full_name,
            "dob": dob,
            "phone": phone,
            "email": email,
            "ssn": ssn,
            "clinical_note": (
                f"Patient {full_name}, DOB {dob}, phone {phone}, email {email}: "
                f"SpO2 {reading['spo2']}%, BP {reading['systolic_bp']}/{reading['diastolic_bp']}, "
                f"HR {reading['heart_rate']} bpm."
            ),
            **reading,
            "risk_level": risk_label,
            "risk_code": RISK_TO_INT[risk_label],
        }
        clean_record = deidentify_record(raw_record, use_gemini=False)
        clean_rows.append(clean_record)

        if include_raw_preview and len(raw_preview) < 5:
            raw_preview.append({"raw": raw_record, "deidentified": clean_record})

    df = pd.DataFrame(clean_rows)
    if include_raw_preview:
        return df, raw_preview
    return df

