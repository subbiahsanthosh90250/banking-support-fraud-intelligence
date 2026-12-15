"""NLP Layer: Intent classification and sentiment/urgency detection."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CATEGORY_NORMALIZATION,
    MODELS_DIR,
    POLICY_FILES,
    QA_PAIRS_JSON,
    SENTIMENT_URGENCY_WEIGHTS,
    TICKETS_CSV,
)
from src.utils import clean_query_text, get_logger

logger = get_logger(__name__)

# Domain lexicon used to boost urgency & sentiment detection on unseen queries
HIGH_URGENCY_PATTERNS = [
    r"\bunauthorized\b",
    r"\bnever requested\b",
    r"\bwithout my (?:knowledge|consent|permission)\b",
    r"\bdidn'?t (?:make|authorize|do|shop)\b",
    r"\bstolen\b",
    r"\bfraud\b",
    r"\bscam\b",
    r"\bphishing\b",
    r"\bvishing\b",
    r"\bsim swap\b",
    r"\bcvv\b",
    r"\botp\b",
    r"\burgent\b",
    r"\bimmediately\b",
    r"\bemergency\b",
    r"\bblocked\b",
    r"\bfrozen\b",
    r"\brestricted\b",
    r"\blost my job\b",
]

FRUSTRATED_PATTERNS = [
    r"\bworst\b",
    r"\bterrible\b",
    r"\bpathetic\b",
    r"\bwhy is\b",
    r"\bstill not\b",
    r"\bkeep(?:s)? failing\b",
    r"\bhasn'?t been\b",
    r"\brejected\b",
    r"\bdenied\b",
    r"\bno response\b",
]

CONFUSED_PATTERNS = [
    r"\bhow do i\b",
    r"\bwhat documents\b",
    r"\bwhat is\b",
    r"\bhow long\b",
    r"\bhow often\b",
    r"\bcan i\b",
    r"\bminimum\b",
    r"\bmaximum\b",
    r"\?",
]


def _build_policy_seed_examples() -> List[Tuple[str, str]]:
    """Generate clean domain-level seed phrases from banking policy section headers.

    These complement ticket templates with formal policy terminology (e.g., V-CIP,
    CIBIL, foreclosure, zero liability, NEFT) without using evaluation Q&A pairs.
    """
    seeds = [
        # Fraud/Unauthorized
        ("unauthorized transaction card block chargeback dispute zero liability RBI", "Fraud/Unauthorized"),
        ("vishing phishing otp cvv pin fraud reporting SAR FIU-IND", "Fraud/Unauthorized"),
        ("duplicate charge failed UPI transaction auto reversal refund dispute", "Fraud/Unauthorized"),
        ("merchant dispute ATM cash not dispensed IMPS NEFT reversal", "Fraud/Unauthorized"),
        ("card skimming account takeover SIM swap unrecognized debit", "Fraud/Unauthorized"),
        # Loan
        ("minimum CIBIL score eligibility personal loan home loan car loan education loan", "Loan"),
        ("loan processing timeline interest rate foreclosure prepayment moratorium EMI", "Loan"),
        ("loan application rejected credit score co-applicant restructuring", "Loan"),
        ("NACH mandate loan disbursement property documents business loan GST ITR", "Loan"),
        # KYC
        ("KYC documents Aadhaar PAN passport driving licence voter ID OVD", "KYC"),
        ("V-CIP video KYC liveliness check periodic KYC update refresh", "KYC"),
        ("account restricted freeze pending KYC compliance FIU-IND PMLA", "KYC"),
        ("name mismatch Aadhaar gazette affidavit re-KYC dormant reactivation", "KYC"),
        # Account Access
        ("net banking locked out failed login attempts IPIN reset unlock account", "Account Access"),
        ("mobile banking app login password reset debit card PIN", "Account Access"),
        ("salary not credited NEFT RTGS account balance statement", "Account Access"),
        ("open joint account savings account operational mode either or survivor", "Account Access"),
    ]
    return seeds


class BankingNLPEngine:
    """Unified NLP module for banking intent classification and sentiment/urgency analysis."""

    def __init__(self) -> None:
        """Initialize empty NLP pipelines and metadata."""
        self.intent_pipeline: Pipeline | None = None
        self.sentiment_pipeline: Pipeline | None = None
        self.metrics: Dict[str, Any] = {}

    @staticmethod
    def _create_intent_pipeline(model_name: str = "logreg") -> Pipeline:
        """Build a TF-IDF + linear classifier pipeline for intent classification."""
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=6000,
            strip_accents="unicode",
        )
        if model_name == "linearsvc":
            clf = LinearSVC(C=1.5, class_weight="balanced", random_state=42)
        elif model_name == "nb":
            clf = MultinomialNB(alpha=0.5)
        else:
            clf = LogisticRegression(
                C=4.0, max_iter=1000, class_weight="balanced", random_state=42
            )
        return Pipeline([("tfidf", vectorizer), ("clf", clf)])

    def train(
        self,
        tickets_csv: Path = TICKETS_CSV,
        qa_json: Path = QA_PAIRS_JSON,
    ) -> Dict[str, Any]:
        """Train intent and sentiment models and evaluate on CV and unseen Q&A pairs."""
        df = pd.read_csv(tickets_csv)
        df["clean_query"] = df["query_text"].astype(str).apply(clean_query_text)
        df["category_norm"] = df["category"].map(
            lambda x: CATEGORY_NORMALIZATION.get(x, x)
        )

        x_tickets = df["clean_query"].tolist()
        y_intent = df["category_norm"].tolist()
        groups = df["sub_category"].astype(str).tolist()

        # 1. Benchmark candidate intent classifiers using 5-fold Stratified CV
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        gkf = GroupKFold(n_splits=5)

        candidate_results: Dict[str, Dict[str, float]] = {}
        for name in ["logreg", "linearsvc", "nb"]:
            pipe = self._create_intent_pipeline(name)
            strat_scores = cross_val_score(
                pipe, x_tickets, y_intent, cv=skf, scoring="accuracy"
            )
            group_scores = cross_val_score(
                pipe, x_tickets, y_intent, cv=gkf, groups=groups, scoring="accuracy"
            )
            candidate_results[name] = {
                "stratified_cv_acc": round(float(np.mean(strat_scores)), 4),
                "group_cv_acc": round(float(np.mean(group_scores)), 4),
            }

        # 2. Train final Intent Classifier with ticket data + formal policy term seeds
        seeds = _build_policy_seed_examples()
        x_train = x_tickets + [s[0] for s in seeds]
        y_train = y_intent + [s[1] for s in seeds]

        self.intent_pipeline = self._create_intent_pipeline("logreg")
        self.intent_pipeline.fit(x_train, y_train)

        # 3. Evaluate Out-of-Distribution generalization on unseen 04_qa_pairs.json
        with open(qa_json, "r", encoding="utf-8") as f:
            qa_data = json.load(f)

        qa_queries = [clean_query_text(item["question"]) for item in qa_data]
        qa_true = [
            CATEGORY_NORMALIZATION.get(item["category"], item["category"])
            for item in qa_data
        ]
        qa_pred = self.intent_pipeline.predict(qa_queries).tolist()
        ood_acc = float(accuracy_score(qa_true, qa_pred))
        ood_f1 = float(f1_score(qa_true, qa_pred, average="weighted"))
        ood_report = classification_report(
            qa_true, qa_pred, output_dict=True, zero_division=0
        )

        # 4. Train Sentiment Classifier on ticket corpus
        y_sentiment = df["sentiment"].astype(str).tolist()
        self.sentiment_pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2), sublinear_tf=True, max_features=4000
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=1.5, max_iter=1000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        )
        sent_cv = cross_val_score(
            self.sentiment_pipeline, x_tickets, y_sentiment, cv=skf, scoring="accuracy"
        )
        self.sentiment_pipeline.fit(x_tickets, y_sentiment)

        self.metrics = {
            "intent_candidates": candidate_results,
            "intent_stratified_cv_accuracy": candidate_results["logreg"]["stratified_cv_acc"],
            "intent_group_cv_accuracy": candidate_results["logreg"]["group_cv_acc"],
            "intent_ood_qa_accuracy": round(ood_acc, 4),
            "intent_ood_qa_f1": round(ood_f1, 4),
            "intent_ood_per_class": {
                k: round(v["f1-score"], 4)
                for k, v in ood_report.items()
                if isinstance(v, dict) and "f1-score" in v
            },
            "sentiment_cv_accuracy": round(float(np.mean(sent_cv)), 4),
            "training_ticket_count": len(df),
            "ood_eval_count": len(qa_data),
        }
        logger.info("Trained NLP engine metrics: %s", self.metrics)
        return self.metrics

    def predict(self, query_text: str) -> Dict[str, Any]:
        """Predict banking intent, confidence, sentiment, and continuous urgency score."""
        if self.intent_pipeline is None or self.sentiment_pipeline is None:
            raise RuntimeError("NLP engine is not trained or loaded.")

        cleaned = clean_query_text(query_text)
        if not cleaned:
            return {
                "intent": "Account Access",
                "intent_confidence": 0.0,
                "intent_probabilities": {},
                "sentiment": "Neutral",
                "urgency_score": 0.2,
                "urgency_label": "Normal",
            }

        probs = self.intent_pipeline.predict_proba([cleaned])[0]
        classes = list(self.intent_pipeline.classes_)
        best_idx = int(np.argmax(probs))
        intent = classes[best_idx]
        intent_conf = float(probs[best_idx])
        intent_probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

        # Hybrid Sentiment + Urgency scoring
        ml_sentiment = str(self.sentiment_pipeline.predict([cleaned])[0])
        lower_q = cleaned.lower()

        urgency_hits = sum(1 for p in HIGH_URGENCY_PATTERNS if re.search(p, lower_q))
        frustrated_hits = sum(1 for p in FRUSTRATED_PATTERNS if re.search(p, lower_q))
        confused_hits = sum(1 for p in CONFUSED_PATTERNS if re.search(p, lower_q))
        has_exclaim = "!" in cleaned

        if urgency_hits >= 1 or (intent == "Fraud/Unauthorized" and has_exclaim):
            sentiment = "Urgent" if urgency_hits >= 2 or has_exclaim else "Anxious"
        elif frustrated_hits >= 1:
            sentiment = "Frustrated"
        elif confused_hits >= 1:
            sentiment = "Confused"
        else:
            sentiment = ml_sentiment

        base_urgency = SENTIMENT_URGENCY_WEIGHTS.get(sentiment, 0.3)
        urgency_boost = min(0.35, 0.12 * urgency_hits + (0.08 if has_exclaim else 0.0))
        if intent == "Fraud/Unauthorized":
            urgency_boost += 0.12
        urgency_score = round(min(1.0, max(0.1, 0.65 * base_urgency + urgency_boost)), 3)

        if urgency_score >= 0.75:
            urgency_label = "Critical / Immediate"
        elif urgency_score >= 0.50:
            urgency_label = "Elevated"
        else:
            urgency_label = "Normal"

        return {
            "intent": intent,
            "intent_confidence": round(intent_conf, 4),
            "intent_probabilities": intent_probs,
            "sentiment": sentiment,
            "urgency_score": urgency_score,
            "urgency_label": urgency_label,
        }

    def save(self, models_dir: Path = MODELS_DIR) -> Path:
        """Persist trained NLP pipelines and metrics to disk."""
        models_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = models_dir / "nlp_engine.joblib"
        joblib.dump(
            {
                "intent_pipeline": self.intent_pipeline,
                "sentiment_pipeline": self.sentiment_pipeline,
                "metrics": self.metrics,
            },
            artifact_path,
        )
        logger.info("Saved NLP engine to %s", artifact_path)
        return artifact_path

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "BankingNLPEngine":
        """Load a previously trained NLP engine from disk."""
        artifact_path = models_dir / "nlp_engine.joblib"
        data = joblib.load(artifact_path)
        engine = cls()
        engine.intent_pipeline = data["intent_pipeline"]
        engine.sentiment_pipeline = data["sentiment_pipeline"]
        engine.metrics = data.get("metrics", {})
        return engine
