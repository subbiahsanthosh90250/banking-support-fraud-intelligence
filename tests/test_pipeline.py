"""Unit and integration tests for the Banking Support & Fraud Intelligence System."""

import unittest

from src.action_engine import assess_risk_and_actions
from src.config import DB_PATH, MODELS_DIR
from src.database import (
    get_connection,
    get_database_summary,
    get_tickets_paginated,
    get_transactions_paginated,
    log_ai_query,
)
from src.fraud_model import FraudDetectionEngine
from src.nlp_engine import BankingNLPEngine
from src.rag_engine import BankingRAGEngine


class TestBankingPipeline(unittest.TestCase):
    """End-to-end tests covering SQLite DB, NLP, FAISS RAG, Fraud ML, and Action Engine."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load trained model engines once for the test suite."""
        cls.nlp = BankingNLPEngine.load(MODELS_DIR)
        cls.rag = BankingRAGEngine.load(MODELS_DIR)
        cls.fraud = FraudDetectionEngine.load(MODELS_DIR)

    def test_database_seeded_and_paginated(self) -> None:
        """Verify SQLite database has seeded rows and supports pagination."""
        self.assertTrue(DB_PATH.exists())
        summary = get_database_summary(DB_PATH)
        self.assertEqual(summary["total_tickets"], 200)
        self.assertEqual(summary["total_transactions"], 2000)
        self.assertEqual(summary["fraud_transactions"], 244)

        df_tickets, total_t = get_tickets_paginated(page=1, page_size=10, category="Loan")
        self.assertEqual(total_t, 50)
        self.assertEqual(len(df_tickets), 10)

        df_tx, total_tx = get_transactions_paginated(
            page=1, page_size=15, fraud_filter="Fraud Only"
        )
        self.assertEqual(total_tx, 244)
        self.assertEqual(len(df_tx), 15)

    def test_nlp_intent_and_sentiment(self) -> None:
        """Verify NLP engine classifies intents and flags high urgency on fraud queries."""
        res_fraud = self.nlp.predict("I see a transaction of ₹10,000 I didn't make!")
        self.assertEqual(res_fraud["intent"], "Fraud/Unauthorized")
        self.assertGreaterEqual(res_fraud["urgency_score"], 0.65)

        res_loan = self.nlp.predict("What is the minimum CIBIL score for a personal loan?")
        self.assertEqual(res_loan["intent"], "Loan")

        res_kyc = self.nlp.predict("My video KYC keeps failing, what documents do I need?")
        self.assertEqual(res_kyc["intent"], "KYC")

        res_access = self.nlp.predict(
            "I am locked out of my net banking after failed login attempts"
        )
        self.assertEqual(res_access["intent"], "Account Access")

    def test_rag_retrieval_and_generation(self) -> None:
        """Verify FAISS retriever returns grounded policy chunks and generates a response."""
        docs = self.rag.retrieve(
            "I see an unauthorized transaction of ₹15,000 I didn't make",
            top_k=4,
            intent_hint="Fraud/Unauthorized",
        )
        self.assertEqual(len(docs), 4)
        self.assertTrue(any("Fraud Handling Policy" in d["source_name"] for d in docs))

        actions = ["Block card immediately", "Raise fraud dispute"]
        generated = self.rag.generate_response(
            query="I see an unauthorized transaction of ₹15,000 I didn't make",
            intent="Fraud/Unauthorized",
            sentiment="Urgent",
            risk_level="High",
            suggested_actions=actions,
            retrieved_docs=docs,
        )
        self.assertIn("Fraud Handling Policy", generated["response_text"])
        self.assertIn("Block card", generated["response_text"])

    def test_fraud_ml_scoring(self) -> None:
        """Verify fraud ML scorer distinguishes normal domestic vs suspicious international txns."""
        low_risk = self.fraud.score_transaction(
            amount_inr=650.0,
            hour_of_day=14,
            day_of_week="Wednesday",
            transaction_type="UPI",
            merchant_category="Food Delivery",
            city="Chennai",
            is_international="No",
            velocity_flag="No",
            geo_anomaly_flag="No",
            high_amount_flag="No",
        )
        high_risk = self.fraud.score_transaction(
            amount_inr=42000.0,
            hour_of_day=2,
            day_of_week="Sunday",
            transaction_type="Card-Not-Present",
            merchant_category="International",
            city="Dubai",
            is_international="Yes",
            velocity_flag="Yes",
            geo_anomaly_flag="Yes",
            high_amount_flag="Yes",
        )
        self.assertLess(low_risk["fraud_probability"], 0.35)
        self.assertGreaterEqual(high_risk["fraud_probability"], 0.70)
        self.assertEqual(high_risk["risk_level"], "High")

    def test_action_engine_and_query_logging(self) -> None:
        """Verify action recommendation rules and audit logging to SQLite."""
        action = assess_risk_and_actions(
            query_text="Someone used my OTP to transfer ₹65,000 without consent",
            intent="Fraud/Unauthorized",
            sentiment="Urgent",
            urgency_score=0.95,
        )
        self.assertEqual(action["risk_level"], "High")
        self.assertTrue(action["escalate"])
        self.assertEqual(action["detected_amount_inr"], 65000.0)
        self.assertGreaterEqual(len(action["suggested_actions"]), 3)

        log_id = log_ai_query(
            query_text="Test query",
            predicted_intent="Fraud/Unauthorized",
            intent_confidence=0.95,
            predicted_sentiment="Urgent",
            urgency_score=0.9,
            risk_level="High",
            risk_score=0.91,
            suggested_actions=action["suggested_actions"],
            retrieved_sources=["Fraud Handling Policy"],
            response_text="Test grounded response",
            latency_ms=12.5,
        )
        self.assertGreater(log_id, 0)
        with get_connection(DB_PATH) as conn:
            conn.execute("DELETE FROM ai_query_logs WHERE log_id = ?;", (log_id,))
            conn.execute("DELETE FROM ai_query_logs WHERE query_text = 'Test query';")
            conn.commit()


if __name__ == "__main__":
    unittest.main()
