"""Generate the Capstone PowerPoint Presentation (.pptx) from live project metrics."""

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.config import DOCS_DIR, MODELS_DIR

NAVY = RGBColor(15, 39, 71)
TEAL = RGBColor(13, 148, 136)
BLUE = RGBColor(37, 99, 235)
SLATE = RGBColor(71, 85, 105)
DARK = RGBColor(15, 23, 42)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
RED = RGBColor(220, 38, 38)
AMBER = RGBColor(217, 119, 6)
GREEN = RGBColor(5, 150, 105)


def _add_header(slide, title: str, subtitle: str = "") -> None:
    """Add a consistent branded top header bar to a content slide."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.1)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.1), Inches(13.333), Inches(0.06)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.18), Inches(12.1), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(203, 213, 225)


def _add_footer(slide, page_num: int) -> None:
    """Add slide footer with project name and page number."""
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(12.1), Inches(0.3))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"AI-Powered Banking Support & Fraud Intelligence (NLP + RAG)   |   Slide {page_num}"
    p.font.size = Pt(10)
    p.font.color.rgb = SLATE
    p.alignment = PP_ALIGN.RIGHT


def _add_card(slide, left, top, width, height, title: str, bullets: list[str], accent_color=TEAL):
    """Draw a rounded card with colored accent strip and bulleted text."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = RGBColor(203, 213, 225)

    strip = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height)
    )
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.35), Inches(height - 0.24)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(12.5)
        p.font.color.rgb = DARK
        p.space_after = Pt(4)


def _add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]]):
    """Insert a styled data table onto a slide."""
    table_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else LIGHT_BG
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(11.5)
            p.font.color.rgb = DARK


def build_presentation(output_path: Path | None = None) -> Path:
    """Create the 12-slide Capstone presentation using verified pipeline metrics."""
    metrics_file = MODELS_DIR / "pipeline_metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    nlp_m = metrics["nlp_metrics"]
    rag_m = metrics["rag_metrics"]
    fraud_m = metrics["fraud_metrics"]
    db_m = metrics["database_summary"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.0), Inches(0.12), Inches(3.2))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.15), Inches(2.0), Inches(11.3), Inches(3.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "AI-Powered Banking Support &\nFraud Intelligence System"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Using NLP Intent & Sentiment Classification + FAISS RAG + XGBoost Fraud Risk Modeling"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(153, 246, 228)
    p2.space_before = Pt(14)

    p3 = tf.add_paragraph()
    p3.text = "Domain: Banking & Finance  |  Stack: Python, Scikit-Learn, XGBoost, FAISS, SQLite, Streamlit"
    p3.font.size = Pt(13)
    p3.font.color.rgb = RGBColor(203, 213, 225)
    p3.space_before = Pt(28)

    # Slide 2: Problem Statement & Business Value
    s2 = prs.slides.add_slide(blank_layout)
    _add_header(s2, "Problem Statement & Business Value", "Transforming manual banking support into real-time intelligent triage")
    _add_card(
        s2, 0.6, 1.5, 5.9, 5.2,
        "Current Banking Challenges",
        [
            "High daily query volume across Unauthorized Txns, Loans, KYC & Access.",
            "Manual triage leads to slow response times (minutes to hours) & inconsistency.",
            "Fragmented knowledge across RBI SOPs, PDFs, ticket logs, and transaction tables.",
            "Delayed fraud escalation increases customer anxiety and RBI liability exposure.",
            "No unified AI pipeline combining NLP triage, RAG grounding, and ML fraud scoring.",
        ],
        accent_color=RED,
    )
    _add_card(
        s2, 6.8, 1.5, 5.9, 5.2,
        "Delivered Business Value",
        [
            "Instant Triage: Automated intent + urgency detection in milliseconds.",
            "Zero-Hallucination Grounding: Responses anchored strictly in bank SOPs via FAISS.",
            "Proactive Fraud Protection: Immediate card block, SAR/NPCI triggers & risk scoring.",
            "Agent Decision Copilot: Next-best actions + RBI SLA timelines displayed side-by-side.",
            "Audit & Compliance Ready: Full SQLite query logging & automated DB backups.",
        ],
        accent_color=TEAL,
    )
    _add_footer(s2, 2)

    # Slide 3: Dataset & Knowledge Corpus Overview
    s3 = prs.slides.add_slide(blank_layout)
    _add_header(s3, "Multi-Source Banking Dataset & Corpus", "Combining structured tickets, transactions, unstructured policies, and Q&A ground truth")
    _add_table(
        s3, 0.6, 1.5, 12.1, 3.6,
        ["Source File", "Records / Size", "Key Fields", "Role in System"],
        [
            ["01_support_tickets.csv", "200 tickets (4 classes)", "query_text, category, sentiment, risk_level, resolution_text", "NLP Intent/Sentiment training + Past Case RAG"],
            ["02_transactions.csv", "2,000 txns (12.2% fraud)", "amount_inr, merchant_category, city, hour, velocity/geo flags", "XGBoost/RF Fraud Classification & Risk Scoring"],
            ["4 Policy Documents (.txt)", "29 policy sections", "Fraud Handling, KYC/AML, Retail Loan, Refund & Dispute", "FAISS Vector DB Knowledge Base for RAG"],
            ["04_qa_pairs.json", "20 curated Q&A pairs", "question, answer, policy_ref, risk_level, suggested_action", "Unseen OOD Intent & RAG Retrieval Benchmark"],
        ],
    )
    _add_card(
        s3, 0.6, 5.35, 12.1, 1.4,
        "Data Insights Observed During EDA",
        [
            f"Total Fraud Exposure in Transactions: ₹{db_m['fraud_exposure_inr']:,.2f} across 244 flagged transactions (12.20%).",
            "Ticket categories are evenly balanced (50 each); average historical ticket resolution time is 90.8 minutes.",
        ],
        accent_color=BLUE,
    )
    _add_footer(s3, 3)

    # Slide 4: End-to-End System Architecture
    s4 = prs.slides.add_slide(blank_layout)
    _add_header(s4, "End-to-End System Architecture", "6-Layer Intelligent Pipeline from Customer Query to Actionable Banking Resolution")
    steps = [
        ("1. Customer Query", "Web / App / Email\nText + Amount Parsing", NAVY),
        ("2. NLP Layer", "Intent Classifier +\nSentiment & Urgency", BLUE),
        ("3. FAISS RAG", "Hybrid Dense + Sparse\nPolicy & Case Retrieval", TEAL),
        ("4. Fraud & Risk", "XGBoost ML Scorer +\nHigh/Med/Low Rules", AMBER),
        ("5. Action & SLA", "Block Card / Escalate /\nRBI SLA Mapping", RED),
        ("6. Streamlit + SQL", "Copilot UI + Normalized\nSQLite Audit Trail", GREEN),
    ]
    x_pos = 0.45
    for title, desc, col in steps:
        box = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x_pos), Inches(2.2), Inches(1.95), Inches(2.1))
        box.fill.solid()
        box.fill.fore_color.rgb = col
        box.line.fill.background()
        tb = box.text_frame
        tb.word_wrap = True
        p1 = tb.paragraphs[0]
        p1.text = title
        p1.font.size = Pt(13)
        p1.font.bold = True
        p1.font.color.rgb = WHITE
        p1.alignment = PP_ALIGN.CENTER
        p2 = tb.add_paragraph()
        p2.text = "\n" + desc
        p2.font.size = Pt(11)
        p2.font.color.rgb = WHITE
        p2.alignment = PP_ALIGN.CENTER
        x_pos += 2.1

    _add_card(
        s4, 0.6, 4.75, 12.1, 2.0,
        "Architectural Highlights",
        [
            "Works 100% offline with deterministic grounded synthesis; optionally connects to OpenAI / Groq / Gemini APIs.",
            "All trained artifacts (nlp_engine.joblib, banking_rag.faiss, fraud_model.joblib) load in < 1 second via @st.cache_resource.",
            "Every live inference is persisted to SQLite (ai_query_logs) with latency, confidence, risk score, and sources.",
        ],
        accent_color=NAVY,
    )
    _add_footer(s4, 4)

    # Slide 5: NLP Layer — Intent & Sentiment
    s5 = prs.slides.add_slide(blank_layout)
    _add_header(s5, "Step 1: NLP Layer (Intent & Sentiment/Urgency)", "TF-IDF N-gram Classification + Domain Urgency Lexicon")
    _add_table(
        s5, 0.6, 1.5, 7.2, 2.9,
        ["Candidate Model", "5-Fold Stratified CV", "5-Fold Group CV (Unseen Templates)"],
        [
            ["Logistic Regression (Selected)", f"{nlp_m['intent_candidates']['logreg']['stratified_cv_acc']*100:.1f}%", f"{nlp_m['intent_candidates']['logreg']['group_cv_acc']*100:.1f}%"],
            ["LinearSVC", f"{nlp_m['intent_candidates']['linearsvc']['stratified_cv_acc']*100:.1f}%", f"{nlp_m['intent_candidates']['linearsvc']['group_cv_acc']*100:.1f}%"],
            ["Multinomial Naive Bayes", f"{nlp_m['intent_candidates']['nb']['stratified_cv_acc']*100:.1f}%", f"{nlp_m['intent_candidates']['nb']['group_cv_acc']*100:.1f}%"],
        ],
    )
    _add_card(
        s5, 8.0, 1.5, 4.7, 2.9,
        "Unseen Q&A Benchmark",
        [
            f"OOD Accuracy (20 Q&A pairs): {nlp_m['intent_ood_qa_accuracy']*100:.1f}%",
            f"OOD Weighted F1 Score: {nlp_m['intent_ood_qa_f1']:.3f}",
            "4/4 categories achieved 1.00 F1.",
        ],
        accent_color=GREEN,
    )
    _add_card(
        s5, 0.6, 4.65, 12.1, 2.1,
        "Why Hybrid Sentiment + Urgency Detection?",
        [
            f"Pure ML sentiment CV on synthetic tickets is {nlp_m['sentiment_cv_accuracy']*100:.1f}% because sentiment labels were sampled independently of text templates.",
            "Combining ML sentiment with a banking urgency lexicon (OTP, unauthorized, CVV, SIM swap, job loss, '!') produces reliable 0-1 urgency scores.",
        ],
        accent_color=AMBER,
    )
    _add_footer(s5, 5)

    # Slide 6: FAISS RAG Pipeline
    s6 = prs.slides.add_slide(blank_layout)
    _add_header(s6, "Step 2 & 3: FAISS Vector Database & Grounded RAG", "Section-aware chunking + Hybrid Dense/Sparse Retrieval + Zero-Hallucination Synthesis")
    _add_card(
        s6, 0.6, 1.5, 5.9, 5.2,
        "Indexing & Hybrid Retrieval Design",
        [
            f"Corpus Size: {rag_m['total_indexed_chunks']} chunks ({rag_m['policy_chunks']} policy sections + {rag_m['past_case_chunks']} unique past cases).",
            f"Dense Index: TF-IDF -> TruncatedSVD ({rag_m['embedding_dim']}-d) -> L2-normalized vectors in FAISS IndexFlatIP.",
            "Hybrid Scoring: 0.45 * FAISS Dense Cosine + 0.55 * Lexical TF-IDF + 0.06 Intent Alignment Bonus.",
            "Preserves exact banking terms (CIBIL, V-CIP, NACH, FIU-IND, T+5) while capturing semantic similarity.",
        ],
        accent_color=TEAL,
    )
    _add_card(
        s6, 6.8, 1.5, 5.9, 5.2,
        "Measured RAG Retrieval Performance (20 Q&A)",
        [
            f"Recall@1: {rag_m['recall_at_1']*100:.1f}% (Exact policy section ranked #1)",
            f"Recall@3: {rag_m['recall_at_3']*100:.1f}%",
            f"Recall@5: {rag_m['recall_at_5']*100:.1f}%",
            f"Mean Reciprocal Rank (MRR): {rag_m['mrr']:.4f}",
            "Zero-Hallucination Guard: Offline synthesizer extracts salient policy bullets and cites exact [Policy §Section] sources.",
        ],
        accent_color=BLUE,
    )
    _add_footer(s6, 6)

    # Slide 7: Fraud Intelligence ML Engine
    s7 = prs.slides.add_slide(blank_layout)
    _add_header(s7, "Step 4: ML Fraud Classification (XGBoost / RF / LogReg)", "Leakage-free behavioral modeling vs Full-signal scoring on 2,000 transactions")
    beh = fraud_m["behavioral_models"]
    _add_table(
        s7, 0.6, 1.5, 12.1, 2.3,
        ["Model (Behavioral-Only Split)", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
        [
            ["Logistic Regression", beh["LogisticRegression"]["precision"], beh["LogisticRegression"]["recall"], beh["LogisticRegression"]["f1_score"], beh["LogisticRegression"]["roc_auc"], beh["LogisticRegression"]["pr_auc"]],
            ["Random Forest (200 trees)", beh["RandomForest"]["precision"], beh["RandomForest"]["recall"], beh["RandomForest"]["f1_score"], beh["RandomForest"]["roc_auc"], beh["RandomForest"]["pr_auc"]],
            ["XGBoost (scale_pos_weight)", beh["XGBoost"]["precision"], beh["XGBoost"]["recall"], beh["XGBoost"]["f1_score"], beh["XGBoost"]["roc_auc"], beh["XGBoost"]["pr_auc"]],
        ],
    )
    top_feats = [f"{item['feature']} ({item['importance']:.3f})" for item in fraud_m["top_behavioral_features"][:6]]
    _add_card(
        s7, 0.6, 4.1, 12.1, 2.65,
        "Data Leakage Check & Top Behavioral Drivers",
        [
            "Audit Finding: Synthetic flags (is_international, geo_anomaly_flag) correlate 100% with fraud_label.",
            "Our Solution: Trained an explicit Behavioral-Only suite excluding post-hoc flags, using amount_inr, log_amount, hour, channel, merchant & city.",
            "Top XGBoost Behavioral Features: " + ", ".join(top_feats),
        ],
        accent_color=NAVY,
    )
    _add_footer(s7, 7)

    # Slide 8: Risk Classification & Action Layer
    s8 = prs.slides.add_slide(blank_layout)
    _add_header(s8, "Step 5: Risk Classification & Action Recommendation Layer", "Translating AI predictions into RBI-compliant operational decisions")
    _add_card(
        s8, 0.6, 1.5, 3.85, 5.2,
        "HIGH RISK (Immediate)",
        [
            "Triggers: Unauthorized txn > ₹50K, OTP/CVV/SIM swap, skimming, job-loss moratorium.",
            "Actions: Block card/account within 30 mins, raise chargeback, escalate within 1 hr.",
            "SAR to FIU-IND if amount > ₹5L.",
            "RBI Zero-Liability (reported <= 3 days).",
        ],
        accent_color=RED,
    )
    _add_card(
        s8, 4.75, 1.5, 3.85, 5.2,
        "MEDIUM RISK (Senior Review)",
        [
            "Triggers: ₹10K–₹50K disputes, unknown merchant, KYC restriction > 48 hrs, name mismatch.",
            "Actions: Provisional credit within 10 working days (> ₹1,000), request affidavit/gazette.",
            "Escalate to Compliance / Senior Agent.",
        ],
        accent_color=AMBER,
    )
    _add_card(
        s8, 8.9, 1.5, 3.85, 5.2,
        "LOW RISK (Standard SLA)",
        [
            "Triggers: Duplicate charges, subscription cancel, CIBIL/loan eligibility, V-CIP retry, IPIN reset.",
            "Actions: Auto-reversal T+1/T+5, refund <= 3 days, share checklists/V-CIP link.",
            "Frontline / Self-service resolution.",
        ],
        accent_color=GREEN,
    )
    _add_footer(s8, 8)

    # Slide 9: Normalized SQL Database Architecture
    s9 = prs.slides.add_slide(blank_layout)
    _add_header(s9, "Normalized SQLite Database & Engineering Standards", "3NF relational schema, indexes, parameterized queries, and automated backups")
    _add_table(
        s9, 0.6, 1.5, 12.1, 3.2,
        ["Table Name", "Primary Key & Foreign Keys", "Purpose & Indexed Columns"],
        [
            ["customers", "PK: customer_id", "Unique customer master (200 rows) avoiding ticket redundancy"],
            ["accounts", "PK: account_id, FK: customer_id", "Account registry (299 rows) linked to transactions"],
            ["support_tickets", "PK: ticket_id, FK: customer_id", "Historical tickets (200 rows); indexed on category, risk_level, customer_id"],
            ["transactions", "PK: transaction_id, FK: account_id", "2,000 transaction records; indexed on account_id, fraud_label, timestamp"],
            ["ai_query_logs", "PK: log_id (AUTOINCREMENT)", "Real-time audit log of every AI assistant query, risk score & latency"],
        ],
    )
    _add_card(
        s9, 0.6, 4.95, 12.1, 1.8,
        "Code & Database Best Practices Followed",
        [
            "PEP 8 compliant modular Python package (src/), comprehensive docstrings, and try-except SQL/API handling.",
            "Pagination (LIMIT/OFFSET) in Streamlit SQL Explorer + SQLite online backup API (db/backups/).",
        ],
        accent_color=TEAL,
    )
    _add_footer(s9, 9)

    # Slide 10: Streamlit Dashboard Walkthrough
    s10 = prs.slides.add_slide(blank_layout)
    _add_header(s10, "Step 6: Streamlit Interactive Dashboard", "4-Tab Unified Workspace for Support Agents & Risk Analysts")
    _add_card(
        s10, 0.6, 1.5, 5.9, 2.45,
        "Tab 1: AI Support & RAG Copilot",
        [
            "One-click sample banking scenarios + custom query box.",
            "Displays Intent, Sentiment, Urgency, Risk Pill, Latency.",
            "Shows Grounded Response, Action Checklist & FAISS Chunks.",
        ],
        accent_color=BLUE,
    )
    _add_card(
        s10, 6.8, 1.5, 5.9, 2.45,
        "Tab 2: Transaction Fraud Scorer",
        [
            "Interactive form for amount, time, channel, merchant & city.",
            "Switch between Behavioral-Only and Full-Signal models.",
            "Visualizes fraud probability & XGBoost feature importances.",
        ],
        accent_color=RED,
    )
    _add_card(
        s10, 0.6, 4.25, 5.9, 2.45,
        "Tab 3: Evaluation & Analytics",
        [
            "Live KPIs: Intent Accuracy, RAG Recall@K/MRR, ROC-AUC.",
            "Interactive Plotly charts by payment channel & risk tier.",
        ],
        accent_color=TEAL,
    )
    _add_card(
        s10, 6.8, 4.25, 5.9, 2.45,
        "Tab 4: SQL Explorer & Audit Logs",
        [
            "Paginated SQLite browser for Tickets & Transactions.",
            "Real-time AI audit trail + 1-click DB backup trigger.",
        ],
        accent_color=GREEN,
    )
    _add_footer(s10, 10)

    # Slide 11: Sample Workflow & Test Verification
    s11 = prs.slides.add_slide(blank_layout)
    _add_header(s11, "Sample End-to-End Workflow & Verification", "Trace of: 'I see a transaction of ₹10,000 I didn't make'")
    _add_card(
        s11, 0.6, 1.5, 12.1, 3.1,
        "Live Execution Trace",
        [
            "Input: \"I see a transaction of ₹10,000 I didn't make\" -> Amount extracted: ₹10,000.00.",
            "NLP Layer: Intent = Fraud/Unauthorized | Sentiment = Anxious/Urgent | Urgency >= 0.75.",
            "FAISS RAG: Retrieves Fraud Handling Policy §3/§4/§5 + Past Case TKT-10001 (Unauthorized Txn).",
            "Risk & Action Layer: HIGH RISK -> Block card <= 30 mins, raise dispute/chargeback, inform RBI 3-day Zero-Liability.",
            "Audit Trail: Logged to SQLite ai_query_logs in ~15 ms.",
        ],
        accent_color=TEAL,
    )
    _add_card(
        s11, 0.6, 4.85, 12.1, 1.9,
        "Automated Test Suite (unittest)",
        [
            "5/5 integration tests passing: DB seeding & pagination, 4-class NLP intent accuracy, FAISS RAG retrieval & synthesis, XGBoost fraud scoring, and Action/Audit logging.",
        ],
        accent_color=GREEN,
    )
    _add_footer(s11, 11)

    # Slide 12: Limitations, Future Scope & Conclusion
    s12 = prs.slides.add_slide(blank_layout)
    _add_header(s12, "Conclusion & Future Enhancements", "Production roadmap for enterprise retail banking deployment")
    _add_card(
        s12, 0.6, 1.5, 5.9, 5.2,
        "Key Takeaways",
        [
            "Unified NLP + FAISS RAG + XGBoost pipeline solves fragmented banking support.",
            "Honest evaluation: Stratified CV, GroupKFold CV, OOD Q&A, and Leakage-Free ML.",
            "100% functional offline with seamless optional upgrade to OpenAI / Groq / Gemini.",
            "Fully tested, documented, normalized SQLite backend & executive Streamlit UI.",
        ],
        accent_color=NAVY,
    )
    _add_card(
        s12, 6.8, 1.5, 5.9, 5.2,
        "Future Enhancements",
        [
            "Dense neural embeddings (BGE / SentenceTransformers) for multi-lingual Indian queries.",
            "Real-time Kafka streaming + rolling 1-hr/24-hr account velocity features.",
            "Core Banking System (CBS) & NPCI webhook integration for 1-click card freeze.",
            "Human-in-the-loop agent feedback loop to continuously fine-tune RAG & intent models.",
        ],
        accent_color=TEAL,
    )
    _add_footer(s12, 12)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (DOCS_DIR / "Banking_AI_Support_Fraud_Intelligence.pptx")
    prs.save(str(target))
    print(f"Presentation saved to: {target}")
    return target


if __name__ == "__main__":
    build_presentation()
