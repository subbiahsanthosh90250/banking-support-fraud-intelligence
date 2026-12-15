"""Normalized SQLite database layer with indexing, pagination, and backup support."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.config import DB_BACKUP_DIR, DB_DIR, DB_PATH, TICKETS_CSV, TRANSACTIONS_CSV
from src.utils import get_logger

logger = get_logger(__name__)


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection with foreign keys enabled and dict-like rows."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(db_path: Path = DB_PATH) -> None:
    """Create normalized tables and performance indexes if they do not exist."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS accounts (
        account_id TEXT PRIMARY KEY,
        customer_id TEXT,
        account_type TEXT NOT NULL DEFAULT 'Retail Savings',
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
    );

    CREATE TABLE IF NOT EXISTS support_tickets (
        ticket_id TEXT PRIMARY KEY,
        customer_id TEXT NOT NULL,
        date_created TEXT NOT NULL,
        channel TEXT NOT NULL,
        category TEXT NOT NULL,
        sub_category TEXT NOT NULL,
        query_text TEXT NOT NULL,
        sentiment TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        resolution_text TEXT NOT NULL,
        resolution_time_minutes INTEGER NOT NULL,
        resolved_by TEXT NOT NULL,
        customer_satisfaction INTEGER NOT NULL,
        escalated TEXT NOT NULL,
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
    );

    CREATE TABLE IF NOT EXISTS transactions (
        transaction_id TEXT PRIMARY KEY,
        account_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        amount_inr REAL NOT NULL,
        merchant_name TEXT NOT NULL,
        merchant_category TEXT NOT NULL,
        transaction_type TEXT NOT NULL,
        city TEXT NOT NULL,
        hour_of_day INTEGER NOT NULL,
        day_of_week TEXT NOT NULL,
        is_international TEXT NOT NULL,
        velocity_flag TEXT NOT NULL,
        geo_anomaly_flag TEXT NOT NULL,
        high_amount_flag TEXT NOT NULL,
        fraud_label INTEGER NOT NULL,
        fraud_reason TEXT,
        FOREIGN KEY (account_id) REFERENCES accounts(account_id)
    );

    CREATE TABLE IF NOT EXISTS ai_query_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        query_text TEXT NOT NULL,
        predicted_intent TEXT NOT NULL,
        intent_confidence REAL NOT NULL,
        predicted_sentiment TEXT NOT NULL,
        urgency_score REAL NOT NULL,
        risk_level TEXT NOT NULL,
        risk_score REAL NOT NULL,
        suggested_actions TEXT NOT NULL,
        retrieved_sources TEXT NOT NULL,
        response_text TEXT NOT NULL,
        latency_ms REAL NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_tickets_category ON support_tickets(category);
    CREATE INDEX IF NOT EXISTS idx_tickets_risk ON support_tickets(risk_level);
    CREATE INDEX IF NOT EXISTS idx_tickets_customer ON support_tickets(customer_id);
    CREATE INDEX IF NOT EXISTS idx_txn_account ON transactions(account_id);
    CREATE INDEX IF NOT EXISTS idx_txn_fraud ON transactions(fraud_label);
    CREATE INDEX IF NOT EXISTS idx_txn_timestamp ON transactions(timestamp);
    CREATE INDEX IF NOT EXISTS idx_logs_created ON ai_query_logs(created_at);
    """
    try:
        with get_connection(db_path) as conn:
            conn.executescript(schema_sql)
            conn.commit()
        logger.info("Initialized SQLite schema at %s", db_path)
    except sqlite3.Error as exc:
        logger.error("Failed to initialize database schema: %s", exc)
        raise


def seed_database(
    db_path: Path = DB_PATH,
    tickets_csv: Path = TICKETS_CSV,
    transactions_csv: Path = TRANSACTIONS_CSV,
) -> Dict[str, int]:
    """Load CSV datasets into normalized SQLite tables idempotently."""
    init_schema(db_path)
    tickets_df = pd.read_csv(tickets_csv)
    tx_df = pd.read_csv(transactions_csv)

    try:
        with get_connection(db_path) as conn:
            # 1. Insert unique customers
            unique_customers = [
                (cid, datetime.now(timezone.utc).isoformat())
                for cid in tickets_df["customer_id"].dropna().unique()
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO customers (customer_id, created_at) VALUES (?, ?);",
                unique_customers,
            )

            # 2. Insert unique accounts
            unique_accounts = [
                (aid, None, "Retail Banking")
                for aid in tx_df["account_id"].dropna().unique()
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO accounts (account_id, customer_id, account_type) VALUES (?, ?, ?);",
                unique_accounts,
            )

            # 3. Insert support tickets
            ticket_rows = [
                (
                    row["ticket_id"],
                    row["customer_id"],
                    row["date_created"],
                    row["channel"],
                    row["category"],
                    row["sub_category"],
                    row["query_text"],
                    row["sentiment"],
                    row["risk_level"],
                    row["resolution_text"],
                    int(row["resolution_time_minutes"]),
                    row["resolved_by"],
                    int(row["customer_satisfaction"]),
                    row["escalated"],
                )
                for _, row in tickets_df.iterrows()
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO support_tickets (
                    ticket_id, customer_id, date_created, channel, category,
                    sub_category, query_text, sentiment, risk_level, resolution_text,
                    resolution_time_minutes, resolved_by, customer_satisfaction, escalated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                ticket_rows,
            )

            # 4. Insert transactions
            tx_rows = [
                (
                    row["transaction_id"],
                    row["account_id"],
                    row["timestamp"],
                    float(row["amount_inr"]),
                    row["merchant_name"],
                    row["merchant_category"],
                    row["transaction_type"],
                    row["city"],
                    int(row["hour_of_day"]),
                    row["day_of_week"],
                    row["is_international"],
                    row["velocity_flag"],
                    row["geo_anomaly_flag"],
                    row["high_amount_flag"],
                    int(row["fraud_label"]),
                    None if pd.isna(row["fraud_reason"]) else str(row["fraud_reason"]),
                )
                for _, row in tx_df.iterrows()
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO transactions (
                    transaction_id, account_id, timestamp, amount_inr, merchant_name,
                    merchant_category, transaction_type, city, hour_of_day, day_of_week,
                    is_international, velocity_flag, geo_anomaly_flag, high_amount_flag,
                    fraud_label, fraud_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                tx_rows,
            )
            conn.commit()

        counts = {
            "customers": len(unique_customers),
            "accounts": len(unique_accounts),
            "support_tickets": len(ticket_rows),
            "transactions": len(tx_rows),
        }
        logger.info("Seeded SQLite database: %s", counts)
        return counts
    except sqlite3.Error as exc:
        logger.error("Database seeding error: %s", exc)
        raise


def log_ai_query(
    query_text: str,
    predicted_intent: str,
    intent_confidence: float,
    predicted_sentiment: str,
    urgency_score: float,
    risk_level: str,
    risk_score: float,
    suggested_actions: List[str],
    retrieved_sources: List[str],
    response_text: str,
    latency_ms: float,
    db_path: Path = DB_PATH,
) -> int:
    """Persist an AI assistant inference event to ai_query_logs."""
    try:
        with get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO ai_query_logs (
                    created_at, query_text, predicted_intent, intent_confidence,
                    predicted_sentiment, urgency_score, risk_level, risk_score,
                    suggested_actions, retrieved_sources, response_text, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    query_text,
                    predicted_intent,
                    float(intent_confidence),
                    predicted_sentiment,
                    float(urgency_score),
                    risk_level,
                    float(risk_score),
                    json.dumps(suggested_actions),
                    json.dumps(retrieved_sources),
                    response_text,
                    float(latency_ms),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        logger.error("Failed to log AI query: %s", exc)
        return -1


def get_tickets_paginated(
    page: int = 1,
    page_size: int = 20,
    category: Optional[str] = None,
    risk_level: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Tuple[pd.DataFrame, int]:
    """Fetch paginated support tickets with optional category and risk filters."""
    clauses = []
    params: List[Any] = []
    if category and category != "All":
        clauses.append("category = ?")
        params.append(category)
    if risk_level and risk_level != "All":
        clauses.append("risk_level = ?")
        params.append(risk_level)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    offset = max(page - 1, 0) * page_size

    try:
        with get_connection(db_path) as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM support_tickets {where_sql};", params
            ).fetchone()[0]
            df = pd.read_sql_query(
                f"""
                SELECT ticket_id, date_created, customer_id, channel, category,
                       query_text, sentiment, risk_level, resolution_time_minutes,
                       customer_satisfaction, escalated
                FROM support_tickets
                {where_sql}
                ORDER BY date_created DESC
                LIMIT ? OFFSET ?;
                """,
                conn,
                params=[*params, page_size, offset],
            )
        return df, int(total)
    except sqlite3.Error as exc:
        logger.error("Error querying paginated tickets: %s", exc)
        return pd.DataFrame(), 0


def get_transactions_paginated(
    page: int = 1,
    page_size: int = 25,
    fraud_filter: Optional[str] = None,
    txn_type: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Tuple[pd.DataFrame, int]:
    """Fetch paginated transactions with optional fraud label and channel filters."""
    clauses = []
    params: List[Any] = []
    if fraud_filter == "Fraud Only":
        clauses.append("fraud_label = 1")
    elif fraud_filter == "Legitimate Only":
        clauses.append("fraud_label = 0")
    if txn_type and txn_type != "All":
        clauses.append("transaction_type = ?")
        params.append(txn_type)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    offset = max(page - 1, 0) * page_size

    try:
        with get_connection(db_path) as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM transactions {where_sql};", params
            ).fetchone()[0]
            df = pd.read_sql_query(
                f"""
                SELECT transaction_id, account_id, timestamp, amount_inr,
                       merchant_name, merchant_category, transaction_type, city,
                       is_international, velocity_flag, geo_anomaly_flag,
                       high_amount_flag, fraud_label, fraud_reason
                FROM transactions
                {where_sql}
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?;
                """,
                conn,
                params=[*params, page_size, offset],
            )
        return df, int(total)
    except sqlite3.Error as exc:
        logger.error("Error querying paginated transactions: %s", exc)
        return pd.DataFrame(), 0


def get_recent_query_logs(limit: int = 25, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return recent AI assistant audit logs."""
    try:
        with get_connection(db_path) as conn:
            return pd.read_sql_query(
                """
                SELECT log_id, created_at, query_text, predicted_intent,
                       intent_confidence, predicted_sentiment, risk_level,
                       risk_score, latency_ms
                FROM ai_query_logs
                ORDER BY log_id DESC
                LIMIT ?;
                """,
                conn,
                params=[limit],
            )
    except sqlite3.Error as exc:
        logger.error("Error fetching query logs: %s", exc)
        return pd.DataFrame()


def get_database_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Return aggregated KPIs from SQLite for the analytics dashboard."""
    try:
        with get_connection(db_path) as conn:
            ticket_count = conn.execute("SELECT COUNT(*) FROM support_tickets;").fetchone()[0]
            high_risk_tickets = conn.execute(
                "SELECT COUNT(*) FROM support_tickets WHERE risk_level = 'High';"
            ).fetchone()[0]
            avg_res_time = conn.execute(
                "SELECT ROUND(AVG(resolution_time_minutes), 1) FROM support_tickets;"
            ).fetchone()[0]
            tx_count = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
            fraud_count = conn.execute(
                "SELECT COUNT(*) FROM transactions WHERE fraud_label = 1;"
            ).fetchone()[0]
            fraud_amount = conn.execute(
                "SELECT ROUND(COALESCE(SUM(amount_inr), 0), 2) FROM transactions WHERE fraud_label = 1;"
            ).fetchone()[0]
            log_count = conn.execute("SELECT COUNT(*) FROM ai_query_logs;").fetchone()[0]

        return {
            "total_tickets": int(ticket_count),
            "high_risk_tickets": int(high_risk_tickets),
            "avg_resolution_minutes": float(avg_res_time or 0.0),
            "total_transactions": int(tx_count),
            "fraud_transactions": int(fraud_count),
            "fraud_rate_pct": round((fraud_count / tx_count * 100) if tx_count else 0.0, 2),
            "fraud_exposure_inr": float(fraud_amount or 0.0),
            "ai_queries_logged": int(log_count),
        }
    except sqlite3.Error as exc:
        logger.error("Error fetching database summary: %s", exc)
        return {}


def backup_database(db_path: Path = DB_PATH, backup_dir: Path = DB_BACKUP_DIR) -> Path:
    """Create a consistent timestamped backup of the SQLite database."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"banking_intelligence_{timestamp}.db"
    try:
        with get_connection(db_path) as src_conn:
            with sqlite3.connect(str(backup_path)) as dst_conn:
                src_conn.backup(dst_conn)
        logger.info("Database backup created at %s", backup_path)
        return backup_path
    except sqlite3.Error as exc:
        logger.error("Database backup failed: %s", exc)
        raise
