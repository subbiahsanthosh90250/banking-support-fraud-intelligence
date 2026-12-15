"""Transaction Fraud Classification ML Engine (XGBoost, Random Forest, Logistic Regression)."""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import MODELS_DIR, TRANSACTIONS_CSV
from src.utils import get_logger

logger = get_logger(__name__)

BEHAVIORAL_NUM_COLS = ["amount_inr", "log_amount", "hour_of_day", "is_off_hours", "is_weekend"]
BEHAVIORAL_CAT_COLS = ["transaction_type", "merchant_category", "city"]
SIGNAL_FLAG_COLS = [
    "is_international",
    "velocity_flag",
    "geo_anomaly_flag",
    "high_amount_flag",
]


def engineer_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived temporal and monetary features from raw transaction records."""
    enriched = df.copy()
    enriched["amount_inr"] = pd.to_numeric(enriched["amount_inr"], errors="coerce").fillna(0.0)
    enriched["log_amount"] = np.log1p(np.maximum(enriched["amount_inr"], 0.0))
    enriched["hour_of_day"] = pd.to_numeric(enriched["hour_of_day"], errors="coerce").fillna(12).astype(int)
    enriched["is_off_hours"] = (
        (enriched["hour_of_day"] < 6) | (enriched["hour_of_day"] >= 23)
    ).astype(int)
    enriched["is_weekend"] = (
        enriched["day_of_week"].astype(str).isin(["Saturday", "Sunday"]).astype(int)
    )
    for flag in SIGNAL_FLAG_COLS:
        if flag in enriched.columns:
            enriched[flag] = (
                enriched[flag].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)
            )
    return enriched


class FraudDetectionEngine:
    """Trains, benchmarks, and serves ML fraud risk models on banking transactions."""

    def __init__(self) -> None:
        """Initialize empty model artifacts and benchmark summaries."""
        self.behavioral_model: Pipeline | None = None
        self.full_signal_model: Pipeline | None = None
        self.metrics: Dict[str, Any] = {}
        self.feature_importance: List[Dict[str, Any]] = []

    @staticmethod
    def _build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
        """Create scikit-learn column transformer for numeric and categorical features."""
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    cat_cols,
                ),
            ]
        )

    def _benchmark_suite(
        self,
        x_train: pd.DataFrame,
        x_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        num_cols: List[str],
        cat_cols: List[str],
    ) -> Tuple[Dict[str, Dict[str, Any]], Pipeline]:
        """Train and evaluate LogReg, RandomForest, and XGBoost on a feature subset."""
        pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

        estimators = {
            "LogisticRegression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=42,
            ),
        }

        results: Dict[str, Dict[str, Any]] = {}
        best_xgb_pipe: Pipeline | None = None

        for name, clf in estimators.items():
            pipe = Pipeline(
                [
                    ("prep", self._build_preprocessor(num_cols, cat_cols)),
                    ("clf", clf),
                ]
            )
            pipe.fit(x_train, y_train)
            preds = pipe.predict(x_test)
            probs = pipe.predict_proba(x_test)[:, 1]
            cm = confusion_matrix(y_test, preds).tolist()

            results[name] = {
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
                "confusion_matrix": cm,
            }
            if name == "XGBoost":
                best_xgb_pipe = pipe

        assert best_xgb_pipe is not None
        return results, best_xgb_pipe

    def train(self, transactions_csv: Path = TRANSACTIONS_CSV) -> Dict[str, Any]:
        """Train both Behavioral-Only (leakage-free) and Full-Signal fraud models."""
        raw_df = pd.read_csv(transactions_csv)
        df = engineer_transaction_features(raw_df)
        y = df["fraud_label"].astype(int)

        train_idx, test_idx = train_test_split(
            df.index, test_size=0.2, stratify=y, random_state=42
        )

        # 1. Leakage-Free Behavioral Model (no post-hoc anomaly/international flags)
        beh_cols = BEHAVIORAL_NUM_COLS + BEHAVIORAL_CAT_COLS
        beh_results, self.behavioral_model = self._benchmark_suite(
            df.loc[train_idx, beh_cols],
            df.loc[test_idx, beh_cols],
            y.loc[train_idx],
            y.loc[test_idx],
            BEHAVIORAL_NUM_COLS,
            BEHAVIORAL_CAT_COLS,
        )

        # 2. Full-Signal Model (includes rule flags)
        full_num_cols = BEHAVIORAL_NUM_COLS + SIGNAL_FLAG_COLS
        full_cols = full_num_cols + BEHAVIORAL_CAT_COLS
        full_results, self.full_signal_model = self._benchmark_suite(
            df.loc[train_idx, full_cols],
            df.loc[test_idx, full_cols],
            y.loc[train_idx],
            y.loc[test_idx],
            full_num_cols,
            BEHAVIORAL_CAT_COLS,
        )

        # Extract top behavioral feature importances from XGBoost
        prep: ColumnTransformer = self.behavioral_model.named_steps["prep"]
        xgb_clf: XGBClassifier = self.behavioral_model.named_steps["clf"]
        feature_names = prep.get_feature_names_out()
        importances = xgb_clf.feature_importances_
        pairs = sorted(
            zip(feature_names, importances), key=lambda x: x[1], reverse=True
        )[:12]
        self.feature_importance = [
            {
                "feature": fname.replace("num__", "").replace("cat__", ""),
                "importance": round(float(imp), 4),
            }
            for fname, imp in pairs
        ]

        self.metrics = {
            "dataset_rows": int(len(df)),
            "fraud_cases": int(y.sum()),
            "fraud_rate": round(float(y.mean()), 4),
            "behavioral_models": beh_results,
            "full_signal_models": full_results,
            "top_behavioral_features": self.feature_importance,
        }
        logger.info("Trained FraudDetectionEngine. Behavioral XGBoost: %s", beh_results["XGBoost"])
        return self.metrics

    def score_transaction(
        self,
        amount_inr: float,
        hour_of_day: int,
        day_of_week: str,
        transaction_type: str,
        merchant_category: str,
        city: str,
        is_international: str = "No",
        velocity_flag: str = "No",
        geo_anomaly_flag: str = "No",
        high_amount_flag: str = "No",
        use_full_signal: bool = True,
    ) -> Dict[str, Any]:
        """Score a single transaction and return fraud probability, risk tier, and reasons."""
        if self.behavioral_model is None or self.full_signal_model is None:
            raise RuntimeError("FraudDetectionEngine is not trained or loaded.")

        sample = pd.DataFrame(
            [
                {
                    "amount_inr": amount_inr,
                    "hour_of_day": hour_of_day,
                    "day_of_week": day_of_week,
                    "transaction_type": transaction_type,
                    "merchant_category": merchant_category,
                    "city": city,
                    "is_international": is_international,
                    "velocity_flag": velocity_flag,
                    "geo_anomaly_flag": geo_anomaly_flag,
                    "high_amount_flag": high_amount_flag,
                }
            ]
        )
        enriched = engineer_transaction_features(sample)
        beh_prob = float(
            self.behavioral_model.predict_proba(
                enriched[BEHAVIORAL_NUM_COLS + BEHAVIORAL_CAT_COLS]
            )[0, 1]
        )
        full_prob = float(
            self.full_signal_model.predict_proba(
                enriched[BEHAVIORAL_NUM_COLS + SIGNAL_FLAG_COLS + BEHAVIORAL_CAT_COLS]
            )[0, 1]
        )

        prob = full_prob if use_full_signal else beh_prob
        if prob >= 0.70:
            risk = "High"
        elif prob >= 0.35:
            risk = "Medium"
        else:
            risk = "Low"

        reasons: List[str] = []
        if amount_inr >= 20000:
            reasons.append(f"High transaction value (₹{amount_inr:,.2f})")
        if hour_of_day < 6 or hour_of_day >= 23:
            reasons.append(f"Off-hours activity ({hour_of_day:02d}:00 hrs)")
        if is_international == "Yes":
            reasons.append("Cross-border / international transaction")
        if geo_anomaly_flag == "Yes":
            reasons.append(f"Geographic anomaly detected ({city})")
        if velocity_flag == "Yes":
            reasons.append("Unusual transaction velocity burst")
        if merchant_category in {"Crypto", "Unknown", "Digital", "International"}:
            reasons.append(f"Elevated-risk merchant category ({merchant_category})")
        if not reasons:
            reasons.append("Transaction aligns with normal domestic spending profile")

        return {
            "fraud_probability": round(prob, 4),
            "behavioral_probability": round(beh_prob, 4),
            "full_signal_probability": round(full_prob, 4),
            "risk_level": risk,
            "risk_factors": reasons,
        }

    def save(self, models_dir: Path = MODELS_DIR) -> Path:
        """Persist trained fraud ML pipelines and metrics to disk."""
        models_dir.mkdir(parents=True, exist_ok=True)
        path = models_dir / "fraud_model.joblib"
        joblib.dump(
            {
                "behavioral_model": self.behavioral_model,
                "full_signal_model": self.full_signal_model,
                "metrics": self.metrics,
                "feature_importance": self.feature_importance,
            },
            path,
        )
        logger.info("Saved fraud ML models to %s", path)
        return path

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "FraudDetectionEngine":
        """Load trained fraud ML pipelines from disk."""
        path = models_dir / "fraud_model.joblib"
        data = joblib.load(path)
        engine = cls()
        engine.behavioral_model = data["behavioral_model"]
        engine.full_signal_model = data["full_signal_model"]
        engine.metrics = data.get("metrics", {})
        engine.feature_importance = data.get("feature_importance", [])
        return engine
