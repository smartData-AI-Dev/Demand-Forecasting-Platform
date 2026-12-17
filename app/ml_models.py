from __future__ import annotations

from datetime import date, timedelta
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.data_gen import (
    FLOWER_CATALOG,
    HUBS,
    INT_TO_RISK,
    RISK_LABELS,
    RISK_TO_INT,
    ThresholdConfig,
    evaluate_thresholds,
    generate_ess_data,
    generate_hss_data,
)


ESS_CATEGORICAL = ["flower_type", "hub"]
ESS_NUMERIC = [
    "day_of_week",
    "month",
    "is_special_event",
    "avg_temp_c",
    "prev_day_sales",
    "rolling_7d_avg_sales",
    "prev_day_wastage",
    "wastage_rate",
    "shelf_life_days",
    "unit_price",
]

HSS_FEATURES = [
    "spo2",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "resp_rate",
    "temperature_c",
    "age",
]


class ESSModelService:
    """Lightweight Linear Regression (Ridge) demand forecasting service for ESS Flower POs."""

    def __init__(self) -> None:
        self.df: pd.DataFrame = pd.DataFrame()
        self.pipeline: Pipeline | None = None
        self.metrics: dict[str, Any] = {}
        self.feature_importance: list[dict[str, Any]] = []
        self.train(num_days=60, seed=42)

    def train(self, num_days: int = 60, seed: int = 42) -> dict[str, Any]:
        self.df = generate_ess_data(num_days=num_days, seed=seed)
        X = self.df[ESS_CATEGORICAL + ESS_NUMERIC]
        y = self.df["actual_demand"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ESS_CATEGORICAL),
                ("num", StandardScaler(), ESS_NUMERIC),
            ]
        )
        model = Ridge(alpha=1.0, random_state=seed)
        self.pipeline = Pipeline([("prep", preprocessor), ("reg", model)])
        self.pipeline.fit(X_train, y_train)

        preds = self.pipeline.predict(X_test)
        self.metrics = {
            "model_name": "Linear Regression (Ridge)",
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "rmse": round(float(root_mean_squared_error(y_test, preds)), 2),
            "r2": round(float(r2_score(y_test, preds)), 4),
            "records": int(len(self.df)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        }

        feature_names = self.pipeline.named_steps["prep"].get_feature_names_out()
        coefs = np.abs(self.pipeline.named_steps["reg"].coef_)
        total = float(np.sum(coefs)) or 1.0
        grouped: dict[str, float] = {}
        for raw_name, coef in zip(feature_names, coefs):
            clean = raw_name.split("__", 1)[-1]
            if clean.startswith("flower_type_"):
                key = "flower_type"
            elif clean.startswith("hub_"):
                key = "hub"
            else:
                key = clean
            grouped[key] = grouped.get(key, 0.0) + float(coef) / total

        self.feature_importance = [
            {"feature": k, "importance": round(v, 4)}
            for k, v in sorted(grouped.items(), key=lambda x: x[1], reverse=True)
        ]
        return self.metrics

    def predict_po(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("ESS model is not trained")

        flower = payload["flower_type"]
        meta = FLOWER_CATALOG.get(flower, FLOWER_CATALOG["Red Rose"])
        prev_sales = float(payload["prev_day_sales"])
        prev_wastage = float(payload["prev_day_wastage"])
        wastage_rate = prev_wastage / max(1.0, prev_sales + prev_wastage)

        row = {
            "flower_type": flower,
            "hub": payload["hub"],
            "day_of_week": int(payload["day_of_week"]),
            "month": int(payload["month"]),
            "is_special_event": int(payload["is_special_event"]),
            "avg_temp_c": float(payload["avg_temp_c"]),
            "prev_day_sales": int(prev_sales),
            "rolling_7d_avg_sales": float(payload["rolling_7d_avg_sales"]),
            "prev_day_wastage": int(prev_wastage),
            "wastage_rate": round(wastage_rate, 4),
            "shelf_life_days": meta["shelf_life_days"],
            "unit_price": meta["unit_price"],
        }
        pred_demand = float(self.pipeline.predict(pd.DataFrame([row]))[0])
        pred_demand_int = max(1, int(round(pred_demand)))

        safety_buffer = float(payload.get("safety_buffer_pct", 5.0)) / 100.0
        recommended_po = int(round(pred_demand_int * (1.0 + wastage_rate * 0.5 + safety_buffer)))
        estimated_cost = round(recommended_po * meta["unit_price"], 2)

        forecast_7d = []
        base_date = date.today()
        rolling = float(payload["rolling_7d_avg_sales"])
        for offset in range(7):
            f_date = base_date + timedelta(days=offset)
            f_row = {
                **row,
                "day_of_week": f_date.weekday(),
                "month": f_date.month,
                "is_special_event": int(payload["is_special_event"]) if offset == 0 else 0,
                "rolling_7d_avg_sales": round(rolling, 1),
            }
            f_pred = max(1, int(round(float(self.pipeline.predict(pd.DataFrame([f_row]))[0]))))
            f_po = int(round(f_pred * (1.0 + wastage_rate * 0.5 + safety_buffer)))
            forecast_7d.append(
                {
                    "date": f_date.isoformat(),
                    "day_name": f_date.strftime("%a"),
                    "predicted_demand": f_pred,
                    "recommended_po": f_po,
                }
            )
            rolling = 0.75 * rolling + 0.25 * f_pred

        return {
            "predicted_demand": pred_demand_int,
            "recommended_po_qty": recommended_po,
            "wastage_rate_pct": round(wastage_rate * 100, 2),
            "unit_price": meta["unit_price"],
            "estimated_po_cost": estimated_cost,
            "shelf_life_days": meta["shelf_life_days"],
            "forecast_7d": forecast_7d,
        }

    def summary(self) -> dict[str, Any]:
        by_flower = (
            self.df.groupby("flower_type")[["actual_demand", "prev_day_wastage"]]
            .mean()
            .round(1)
            .reset_index()
            .to_dict(orient="records")
        )
        sample_rows = self.df.tail(10).to_dict(orient="records")
        return {
            "metrics": self.metrics,
            "feature_importance": self.feature_importance,
            "flower_summary": by_flower,
            "catalog": FLOWER_CATALOG,
            "hubs": HUBS,
            "sample_rows": sample_rows,
        }


class HSSModelService:
    """Lightweight Logistic Regression + PII de-identification + composite threshold engine for HSS."""

    def __init__(self) -> None:
        self.threshold_cfg = ThresholdConfig()
        self.df: pd.DataFrame = pd.DataFrame()
        self.raw_preview: list[dict[str, Any]] = []
        self.pipeline: Pipeline | None = None
        self.metrics: dict[str, Any] = {}
        self.feature_importance: list[dict[str, Any]] = []
        self.train(num_records=400, seed=42)

    def train(
        self,
        num_records: int = 400,
        seed: int = 42,
        threshold_cfg: ThresholdConfig | None = None,
    ) -> dict[str, Any]:
        if threshold_cfg is not None:
            self.threshold_cfg = threshold_cfg

        self.df, self.raw_preview = generate_hss_data(
            num_records=num_records,
            seed=seed,
            threshold_cfg=self.threshold_cfg,
            include_raw_preview=True,
        )
        X = self.df[HSS_FEATURES]
        y = self.df["risk_code"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )

        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
        self.pipeline.fit(X_train, y_train)

        preds = self.pipeline.predict(X_test)
        dist = self.df["risk_level"].value_counts().to_dict()

        self.metrics = {
            "model_name": "Logistic Regression",
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
            "records": int(len(self.df)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "class_distribution": {lbl: int(dist.get(lbl, 0)) for lbl in RISK_LABELS},
        }

        coefs = np.mean(np.abs(self.pipeline.named_steps["clf"].coef_), axis=0)
        total = float(np.sum(coefs)) or 1.0
        self.feature_importance = [
            {"feature": feat, "importance": round(float(imp / total), 4)}
            for feat, imp in sorted(
                zip(HSS_FEATURES, coefs),
                key=lambda x: x[1],
                reverse=True,
            )
        ]
        return self.metrics

    def update_thresholds(self, new_cfg: ThresholdConfig, retrain: bool = True) -> dict[str, Any]:
        self.threshold_cfg = new_cfg
        if retrain:
            return self.train(num_records=max(400, len(self.df)), seed=42, threshold_cfg=new_cfg)
        return self.metrics

    def predict_risk(self, reading: dict[str, float]) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("HSS model is not trained")

        row_df = pd.DataFrame([{feat: float(reading[feat]) for feat in HSS_FEATURES}])
        probs = self.pipeline.predict_proba(row_df)[0]
        pred_code = int(np.argmax(probs))
        ml_risk = INT_TO_RISK[pred_code]

        threshold_risk, triggered_rules = evaluate_thresholds(reading, self.threshold_cfg)
        combined_code = max(RISK_TO_INT[ml_risk], RISK_TO_INT[threshold_risk])
        combined_risk = INT_TO_RISK[combined_code]

        return {
            "ml_risk_level": ml_risk,
            "threshold_risk_level": threshold_risk,
            "combined_risk_level": combined_risk,
            "probabilities": {
                RISK_LABELS[i]: round(float(probs[i]), 4) for i in range(len(RISK_LABELS))
            },
            "triggered_rules": triggered_rules,
        }

    def summary(self) -> dict[str, Any]:
        sample_rows = self.df.head(12).to_dict(orient="records")
        return {
            "metrics": self.metrics,
            "feature_importance": self.feature_importance,
            "thresholds": self.threshold_cfg.model_dump(),
            "sample_rows": sample_rows,
            "pii_preview": self.raw_preview,
        }
