"""End-to-end training & setup pipeline for DB, NLP, FAISS RAG, and Fraud ML models."""

import json
import sys
from pathlib import Path

from src.config import MODELS_DIR
from src.database import backup_database, get_database_summary, seed_database
from src.fraud_model import FraudDetectionEngine
from src.nlp_engine import BankingNLPEngine
from src.rag_engine import BankingRAGEngine
from src.utils import get_logger

logger = get_logger("train_pipeline")


def run_all() -> dict:
    """Execute full database seeding, model training, FAISS indexing, and evaluation."""
    logger.info("=== Step 1/4: Seeding Normalized SQLite Database ===")
    db_counts = seed_database()
    backup_path = backup_database()
    db_summary = get_database_summary()

    logger.info("=== Step 2/4: Training NLP Layer (Intent & Sentiment) ===")
    nlp_engine = BankingNLPEngine()
    nlp_metrics = nlp_engine.train()
    nlp_engine.save()

    logger.info("=== Step 3/4: Building FAISS Vector Index & Benchmarking RAG ===")
    rag_engine = BankingRAGEngine()
    rag_metrics = rag_engine.build_index()
    rag_engine.save()

    logger.info("=== Step 4/4: Training Fraud Classification ML Models ===")
    fraud_engine = FraudDetectionEngine()
    fraud_metrics = fraud_engine.train()
    fraud_engine.save()

    all_metrics = {
        "database_seeded": db_counts,
        "database_backup": str(backup_path.name),
        "database_summary": db_summary,
        "nlp_metrics": nlp_metrics,
        "rag_metrics": rag_metrics,
        "fraud_metrics": fraud_metrics,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(MODELS_DIR) / "pipeline_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    logger.info("Saved consolidated pipeline metrics to %s", metrics_path)
    return all_metrics


if __name__ == "__main__":
    try:
        summary = run_all()
        print("\n=== PIPELINE SUMMARY ===")
        print(json.dumps(summary, indent=2))
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        sys.exit(1)
