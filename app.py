"""Streamlit Dashboard for the AI-Powered Banking Support & Fraud Intelligence System."""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.action_engine import assess_risk_and_actions
from src.config import DB_PATH, MODELS_DIR, RISK_BADGES
from src.database import (
    backup_database,
    get_connection,
    get_database_summary,
    get_recent_query_logs,
    get_tickets_paginated,
    get_transactions_paginated,
    log_ai_query,
)
from src.fraud_model import FraudDetectionEngine
from src.nlp_engine import BankingNLPEngine
from src.rag_engine import BankingRAGEngine
from train_pipeline import run_all

load_dotenv()

st.set_page_config(
    page_title="Banking AI Support & Fraud Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.risk-pill {
    display: inline-block;
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.9rem;
    color: white;
}
.card-box {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_system() -> Dict[str, Any]:
    """Load trained NLP, FAISS RAG, Fraud ML engines, and metrics (auto-builds if missing)."""
    required_files = [
        MODELS_DIR / "nlp_engine.joblib",
        MODELS_DIR / "banking_rag.faiss",
        MODELS_DIR / "rag_store.joblib",
        MODELS_DIR / "fraud_model.joblib",
        MODELS_DIR / "pipeline_metrics.json",
        DB_PATH,
    ]
    if not all(p.exists() for p in required_files):
        run_all()

    nlp = BankingNLPEngine.load(MODELS_DIR)
    rag = BankingRAGEngine.load(MODELS_DIR)
    fraud = FraudDetectionEngine.load(MODELS_DIR)
    metrics = json.loads((MODELS_DIR / "pipeline_metrics.json").read_text(encoding="utf-8"))
    return {"nlp": nlp, "rag": rag, "fraud": fraud, "metrics": metrics}


def render_sidebar() -> Dict[str, Any]:
    """Render sidebar controls for RAG settings, optional LLM mode, and system KPIs."""
    st.sidebar.title("🏦 Banking AI Control")
    st.sidebar.caption("NLP + FAISS RAG + XGBoost Fraud Intelligence")

    llm_provider = st.sidebar.selectbox(
        "Response Generation Mode",
        [
            "Offline Grounded Synthesizer",
            "OpenAI (GPT-4o-mini)",
            "Groq (Llama-3.3-70B)",
            "Google Gemini (2.5 Flash)",
        ],
        help="Offline mode runs 100% locally with zero API keys using FAISS policy synthesis.",
    )

    api_key = None
    if llm_provider != "Offline Grounded Synthesizer":
        env_map = {
            "OpenAI (GPT-4o-mini)": "OPENAI_API_KEY",
            "Groq (Llama-3.3-70B)": "GROQ_API_KEY",
            "Google Gemini (2.5 Flash)": "GEMINI_API_KEY",
        }
        default_key = os.getenv(env_map[llm_provider], "")
        api_key = st.sidebar.text_input(
            f"{llm_provider.split()[0]} API Key",
            value=default_key,
            type="password",
        )

    top_k = st.sidebar.slider("FAISS Top-K Retrieved Chunks", min_value=2, max_value=8, value=4)

    st.sidebar.divider()
    summary = get_database_summary(DB_PATH)
    st.sidebar.subheader("Database Snapshot")
    st.sidebar.metric("Support Tickets", summary.get("total_tickets", 0))
    st.sidebar.metric(
        "Transactions",
        f"{summary.get('total_transactions', 0):,}",
        delta=f"{summary.get('fraud_rate_pct', 0)}% Fraud",
        delta_color="inverse",
    )
    st.sidebar.metric("AI Queries Logged", summary.get("ai_queries_logged", 0))

    if st.sidebar.button("Create SQLite Backup", use_container_width=True):
        try:
            backup_path = backup_database(DB_PATH)
            st.sidebar.success(f"Backup saved: {backup_path.name}")
        except Exception as exc:
            st.sidebar.error(f"Backup failed: {exc}")

    return {"llm_provider": llm_provider, "api_key": api_key, "top_k": top_k}


def render_support_assistant(system: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    """Tab 1: Live NLP + FAISS RAG Banking Customer Support & Risk Copilot."""
    st.subheader("AI Customer Support & Fraud Triage Copilot")
    st.caption(
        "Enter any banking customer query to detect intent, urgency, risk level, "
        "retrieve RBI-aligned policies & similar cases via FAISS, and recommend SOP actions."
    )

    sample_queries = {
        "Unauthorized ₹10,000 Txn": "I see a transaction of ₹10,000 I didn't make on my card!",
        "OTP Phishing / Takeover": "Someone tricked me and used my OTP to transfer ₹65,000 without my consent!",
        "Loan CIBIL Eligibility": "What is the minimum CIBIL score required for a personal loan?",
        "Video KYC Failure": "My video KYC keeps failing. What documents and steps do I need?",
        "Net Banking Locked": "I'm locked out of my net banking after 3 failed login attempts. How do I reset?",
    }

    cols = st.columns(len(sample_queries))
    for col, (label, sample_q) in zip(cols, sample_queries.items()):
        if col.button(label, use_container_width=True):
            st.session_state["query_input"] = sample_q

    query_text = st.text_area(
        "Customer Query",
        key="query_input",
        placeholder="e.g., I see a transaction of ₹10,000 I didn't make",
        height=95,
    )

    if st.button("Analyze & Generate Response", type="primary"):
        if not query_text.strip():
            st.warning("Please enter a customer query or select one of the sample scenarios above.")
            return

        t0 = time.perf_counter()
        nlp_res = system["nlp"].predict(query_text)
        retrieved = system["rag"].retrieve(
            query_text,
            top_k=cfg["top_k"],
            intent_hint=nlp_res["intent"],
        )
        action_res = assess_risk_and_actions(
            query_text=query_text,
            intent=nlp_res["intent"],
            sentiment=nlp_res["sentiment"],
            urgency_score=nlp_res["urgency_score"],
        )
        gen_res = system["rag"].generate_response(
            query=query_text,
            intent=nlp_res["intent"],
            sentiment=nlp_res["sentiment"],
            risk_level=action_res["risk_level"],
            suggested_actions=action_res["suggested_actions"],
            retrieved_docs=retrieved,
            llm_provider=cfg["llm_provider"],
            api_key=cfg["api_key"],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        log_ai_query(
            query_text=query_text,
            predicted_intent=nlp_res["intent"],
            intent_confidence=nlp_res["intent_confidence"],
            predicted_sentiment=nlp_res["sentiment"],
            urgency_score=nlp_res["urgency_score"],
            risk_level=action_res["risk_level"],
            risk_score=action_res["risk_score"],
            suggested_actions=action_res["suggested_actions"],
            retrieved_sources=[d["doc_id"] for d in retrieved],
            response_text=gen_res["response_text"],
            latency_ms=latency_ms,
        )

        # Top KPI row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Detected Intent",
            nlp_res["intent"],
            delta=f"{nlp_res['intent_confidence'] * 100:.1f}% confidence",
        )
        m2.metric(
            "Sentiment & Urgency",
            nlp_res["sentiment"],
            delta=f"Urgency {nlp_res['urgency_score']:.2f} ({nlp_res['urgency_label']})",
            delta_color="inverse" if nlp_res["urgency_score"] >= 0.7 else "normal",
        )
        badge = RISK_BADGES[action_res["risk_level"]]
        m3.markdown(
            f"**Risk Classification**<br>"
            f"<span class='risk-pill' style='background:{badge['color']}'>"
            f"{badge['emoji']} {badge['label']} ({action_res['risk_score']:.2f})"
            f"</span>",
            unsafe_allow_html=True,
        )
        m4.metric("Pipeline Latency", f"{latency_ms:.1f} ms", delta=f"Escalate: {'Yes' if action_res['escalate'] else 'No'}")

        st.divider()
        left_col, right_col = st.columns([1.35, 1.0])

        with left_col:
            st.markdown("### 🤖 Suggested Customer Response")
            st.caption(f"Mode: `{gen_res['generation_mode']}`")
            st.markdown(gen_res["response_text"])

        with right_col:
            st.markdown("### ⚡ Agent Action & SLA Panel")
            st.info(f"**Target Team:** {action_res['target_team']}\n\n**SLA:** {action_res['sla_timeline']}")
            for idx, act in enumerate(action_res["suggested_actions"], start=1):
                st.markdown(f"**{idx}.** {act}")
            if action_res["detected_amount_inr"]:
                st.caption(f"Extracted Amount: ₹{action_res['detected_amount_inr']:,.2f}")

        st.markdown("### 🔍 Retrieved FAISS Context (Policies & Past Cases)")
        for doc in retrieved:
            with st.expander(
                f"[{doc['doc_type'].upper()}] {doc['source_name']} — {doc['section']} "
                f"(Hybrid: {doc['score']:.3f} | FAISS Dense: {doc['dense_score']:.3f} | Lexical: {doc['lexical_score']:.3f})"
            ):
                st.text(doc["text"])


def render_fraud_scorer(system: Dict[str, Any]) -> None:
    """Tab 2: Interactive Transaction Fraud Risk Scorer (XGBoost)."""
    st.subheader("Real-Time Transaction Fraud Intelligence (XGBoost)")
    st.caption(
        "Score individual banking transactions using our ML models trained on 2,000 transaction records."
    )

    with st.form("fraud_scorer_form"):
        c1, c2, c3 = st.columns(3)
        amount_inr = c1.number_input("Amount (INR ₹)", min_value=1.0, max_value=1000000.0, value=34500.0, step=500.0)
        hour_of_day = c2.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=2)
        day_of_week = c3.selectbox(
            "Day of Week",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            index=6,
        )

        c4, c5, c6 = st.columns(3)
        txn_type = c4.selectbox(
            "Transaction Type",
            ["UPI", "Credit Card", "Debit Card", "Net Banking", "Card-Not-Present", "ATM", "NEFT"],
            index=4,
        )
        merchant_cat = c5.selectbox(
            "Merchant Category",
            [
                "E-commerce", "Food Delivery", "Subscription", "Transport", "Travel",
                "Grocery", "Apparel", "Entertainment", "Wallet", "International",
                "Unknown", "Digital", "Crypto",
            ],
            index=9,
        )
        city = c6.selectbox(
            "City",
            [
                "Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune",
                "Kolkata", "Ahmedabad", "Dubai", "London", "New York",
                "Singapore", "Kuala Lumpur", "Unknown",
            ],
            index=8,
        )

        f1, f2, f3, f4, f5 = st.columns(5)
        is_intl = f1.selectbox("International?", ["No", "Yes"], index=1)
        vel_flag = f2.selectbox("Velocity Flag?", ["No", "Yes"], index=1)
        geo_flag = f3.selectbox("Geo Anomaly?", ["No", "Yes"], index=1)
        high_amt_flag = f4.selectbox("High Amount Flag?", ["No", "Yes"], index=1)
        model_mode = f5.selectbox("Model Mode", ["Full-Signal", "Behavioral-Only"])

        submitted = st.form_submit_button("Score Transaction Risk", type="primary")

    if submitted:
        res = system["fraud"].score_transaction(
            amount_inr=amount_inr,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            transaction_type=txn_type,
            merchant_category=merchant_cat,
            city=city,
            is_international=is_intl,
            velocity_flag=vel_flag,
            geo_anomaly_flag=geo_flag,
            high_amount_flag=high_amt_flag,
            use_full_signal=(model_mode == "Full-Signal"),
        )
        r1, r2, r3 = st.columns(3)
        r1.metric("Fraud Probability", f"{res['fraud_probability'] * 100:.1f}%")
        r2.metric("Behavioral Model Prob", f"{res['behavioral_probability'] * 100:.1f}%")
        badge = RISK_BADGES[res["risk_level"]]
        r3.markdown(
            f"**Predicted Risk Tier**<br>"
            f"<span class='risk-pill' style='background:{badge['color']}'>"
            f"{badge['emoji']} {badge['label']}</span>",
            unsafe_allow_html=True,
        )
        st.progress(min(max(res["fraud_probability"], 0.0), 1.0))
        st.markdown("**Detected Risk Drivers:**")
        for reason in res["risk_factors"]:
            st.markdown(f"- {reason}")

    st.divider()
    feat_imp = system["metrics"]["fraud_metrics"].get("top_behavioral_features", [])
    if feat_imp:
        st.markdown("### Top Behavioral XGBoost Feature Importances (Leakage-Free)")
        fig = px.bar(
            pd.DataFrame(feat_imp),
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Blues",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=380, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)


def render_analytics_metrics(system: Dict[str, Any]) -> None:
    """Tab 3: Model Evaluation Benchmarks & Banking Data Insights."""
    st.subheader("Model Benchmarks & Dataset Intelligence")
    metrics = system["metrics"]
    nlp_m = metrics["nlp_metrics"]
    rag_m = metrics["rag_metrics"]
    fraud_m = metrics["fraud_metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Intent OOD Q&A Accuracy", f"{nlp_m['intent_ood_qa_accuracy'] * 100:.1f}%", delta="20 unseen Q&A")
    k2.metric("Intent 5-Fold CV Accuracy", f"{nlp_m['intent_stratified_cv_accuracy'] * 100:.1f}%", delta=f"GroupCV: {nlp_m['intent_group_cv_accuracy']*100:.1f}%")
    k3.metric("RAG Recall@3 / Recall@5", f"{rag_m['recall_at_3']*100:.0f}% / {rag_m['recall_at_5']*100:.0f}%", delta=f"MRR: {rag_m['mrr']:.3f}")
    xgb_beh = fraud_m["behavioral_models"]["XGBoost"]
    k4.metric("XGBoost Fraud ROC-AUC", f"{xgb_beh['roc_auc']:.3f}", delta=f"F1: {xgb_beh['f1_score']:.3f}")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Fraud ML Model Comparison (Behavioral-Only Split)")
        beh_df = pd.DataFrame(fraud_m["behavioral_models"]).T[
            ["precision", "recall", "f1_score", "roc_auc", "pr_auc"]
        ]
        st.dataframe(beh_df, use_container_width=True)

    with c2:
        st.markdown("#### NLP Candidate Model Comparison")
        nlp_df = pd.DataFrame(nlp_m["intent_candidates"]).T
        st.dataframe(nlp_df, use_container_width=True)

    # Query SQLite for live visual distributions
    with get_connection(DB_PATH) as conn:
        tx_by_type = pd.read_sql_query(
            """
            SELECT transaction_type,
                   COUNT(*) AS total_txns,
                   SUM(fraud_label) AS fraud_txns,
                   ROUND(AVG(amount_inr), 2) AS avg_amount_inr
            FROM transactions
            GROUP BY transaction_type
            ORDER BY fraud_txns DESC;
            """,
            conn,
        )
        tickets_by_cat = pd.read_sql_query(
            """
            SELECT category, risk_level, COUNT(*) AS count
            FROM support_tickets
            GROUP BY category, risk_level;
            """,
            conn,
        )

    ch1, ch2 = st.columns(2)
    with ch1:
        fig1 = px.bar(
            tx_by_type,
            x="transaction_type",
            y=["total_txns", "fraud_txns"],
            barmode="group",
            title="Transactions vs Fraud Count by Payment Channel",
        )
        st.plotly_chart(fig1, use_container_width=True)
    with ch2:
        fig2 = px.bar(
            tickets_by_cat,
            x="category",
            y="count",
            color="risk_level",
            title="Support Tickets by Category & Risk Level",
            color_discrete_map={"High": "#DC2626", "Medium": "#D97706", "Low": "#059669"},
        )
        st.plotly_chart(fig2, use_container_width=True)


def render_sql_explorer() -> None:
    """Tab 4: Paginated SQL Explorer & AI Query Audit Logs."""
    st.subheader("SQLite Database Explorer (Normalized & Paginated)")

    subtab1, subtab2, subtab3 = st.tabs(
        ["Support Tickets", "Transactions", "AI Query Audit Logs"]
    )

    with subtab1:
        f1, f2, f3 = st.columns(3)
        cat_filter = f1.selectbox("Category", ["All", "Fraud/Unauthorized", "Loan", "KYC", "Account Access"])
        risk_filter = f2.selectbox("Risk Level", ["All", "High", "Medium", "Low"])
        page_size = f3.selectbox("Rows per page", [10, 20, 50], index=1, key="tkt_ps")

        _, total_rows = get_tickets_paginated(1, page_size, cat_filter, risk_filter, DB_PATH)
        max_page = max(1, (total_rows + page_size - 1) // page_size)
        page = st.number_input("Page", min_value=1, max_value=max_page, value=1, key="tkt_pg")
        df_t, _ = get_tickets_paginated(int(page), int(page_size), cat_filter, risk_filter, DB_PATH)
        st.caption(f"Showing page {page} of {max_page} ({total_rows} matching tickets)")
        st.dataframe(df_t, use_container_width=True)

    with subtab2:
        t1, t2, t3 = st.columns(3)
        fraud_filter = t1.selectbox("Fraud Status", ["All", "Fraud Only", "Legitimate Only"])
        txn_type = t2.selectbox(
            "Channel",
            ["All", "UPI", "Debit Card", "Credit Card", "Net Banking", "Card-Not-Present", "ATM", "NEFT"],
        )
        tx_ps = t3.selectbox("Rows per page", [15, 25, 50], index=1, key="tx_ps")

        _, total_tx = get_transactions_paginated(1, tx_ps, fraud_filter, txn_type, DB_PATH)
        max_tx_page = max(1, (total_tx + tx_ps - 1) // tx_ps)
        tx_page = st.number_input("Page", min_value=1, max_value=max_tx_page, value=1, key="tx_pg")
        df_tx, _ = get_transactions_paginated(int(tx_page), int(tx_ps), fraud_filter, txn_type, DB_PATH)
        st.caption(f"Showing page {tx_page} of {max_tx_page} ({total_tx} matching transactions)")
        st.dataframe(df_tx, use_container_width=True)

    with subtab3:
        logs_df = get_recent_query_logs(limit=50, db_path=DB_PATH)
        if logs_df.empty:
            st.info("No live queries logged yet. Try analyzing a customer query in Tab 1.")
        else:
            st.dataframe(logs_df, use_container_width=True)


def main() -> None:
    """Main Streamlit entrypoint."""
    st.title("🏦 AI-Powered Banking Support & Fraud Intelligence System")
    system = load_system()
    cfg = render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "💬 AI Support & RAG Copilot",
            "🛡️ Transaction Fraud Scorer",
            "📊 Evaluation & Analytics",
            "🗄️ SQL Explorer & Audit Logs",
        ]
    )
    with tab1:
        render_support_assistant(system, cfg)
    with tab2:
        render_fraud_scorer(system)
    with tab3:
        render_analytics_metrics(system)
    with tab4:
        render_sql_explorer()


if __name__ == "__main__":
    main()
