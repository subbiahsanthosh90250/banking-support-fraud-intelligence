"""Central configuration, file paths, and banking domain constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"
DB_DIR = BASE_DIR / "db"
DB_PATH = DB_DIR / "banking_intelligence.db"
DB_BACKUP_DIR = DB_DIR / "backups"
DOCS_DIR = BASE_DIR / "docs"

TICKETS_CSV = DATA_RAW_DIR / "01_support_tickets.csv"
TRANSACTIONS_CSV = DATA_RAW_DIR / "02_transactions.csv"
QA_PAIRS_JSON = DATA_RAW_DIR / "04_qa_pairs.json"

POLICY_FILES = {
    "Fraud Handling Policy": DATA_RAW_DIR / "fraud_handling_policy.txt",
    "KYC Policy": DATA_RAW_DIR / "kyc_policy.txt",
    "Loan Processing Policy": DATA_RAW_DIR / "loan_processing_policy.txt",
    "Refund & Dispute Policy": DATA_RAW_DIR / "refund_dispute_policy.txt",
}

INTENT_CATEGORIES = [
    "Fraud/Unauthorized",
    "Loan",
    "KYC",
    "Account Access",
]

CATEGORY_NORMALIZATION = {
    "Fraud": "Fraud/Unauthorized",
    "Fraud/Unauthorized": "Fraud/Unauthorized",
    "Loan": "Loan",
    "KYC": "KYC",
    "Account Access": "Account Access",
}

SENTIMENT_URGENCY_WEIGHTS = {
    "Urgent": 0.95,
    "Angry": 0.85,
    "Frustrated": 0.72,
    "Anxious": 0.68,
    "Confused": 0.40,
    "Neutral": 0.20,
}

RISK_BADGES = {
    "High": {"color": "#DC2626", "label": "HIGH RISK", "emoji": "🔴"},
    "Medium": {"color": "#D97706", "label": "MEDIUM RISK", "emoji": "🟡"},
    "Low": {"color": "#059669", "label": "LOW RISK", "emoji": "🟢"},
}
