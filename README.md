# AI-Powered Banking Support & Fraud Intelligence System (NLP + RAG)

An end-to-end Banking Customer Support Triage, Policy-Grounded RAG Copilot, and ML Fraud Intelligence platform built with **Python, Scikit-Learn, XGBoost, FAISS, SQLite, and Streamlit**.

---

## Key Capabilities

1. **NLP Intent & Sentiment/Urgency Layer (`src/nlp_engine.py`)**
   - Classifies customer queries into `Fraud/Unauthorized`, `Loan`, `KYC`, and `Account Access`.
   - Hybrid Sentiment & Urgency scorer combining ML predictions with banking distress/fraud lexicons (`OTP`, `CVV`, `SIM swap`, `unauthorized`, etc.).
2. **FAISS Vector Database & RAG Pipeline (`src/rag_engine.py`)**
   - Ingests 4 RBI-aligned policy documents (**29 sections**) + **40 unique historical ticket resolutions** (**69 chunks**).
   - Indexes 68-D L2-normalized embeddings in **`faiss.IndexFlatIP`** fused with sparse TF-IDF lexical scoring.
   - Generates grounded responses offline with exact `[Policy §Section]` citations (or optionally via OpenAI / Groq / Gemini APIs).
3. **Transaction Fraud ML Engine (`src/fraud_model.py`)**
   - Benchmarks **Logistic Regression**, **Random Forest**, and **XGBoost** on `02_transactions.csv` (2,000 rows, 12.2% fraud rate).
   - Explicitly separates **Behavioral-Only (leakage-free)** and **Full-Signal** models.
4. **Risk Classification & Action Engine (`src/action_engine.py`)**
   - Classifies queries into **High / Medium / Low Risk**, maps RBI SLA timelines, and outputs agent SOP checklists (e.g., block card within 30 mins, file SAR > ₹5L, raise NPCI dispute).
5. **Normalized SQLite Backend (`src/database.py`)**
   - 3NF schema (`customers`, `accounts`, `support_tickets`, `transactions`, `ai_query_logs`) with indexes, pagination, and timestamped SQLite backups.
6. **Interactive 4-Tab Streamlit Dashboard (`app.py`)**
   - AI Support & RAG Copilot, Real-Time Transaction Fraud Scorer, Model Benchmarks & Analytics, and Paginated SQL Explorer.

---

## Project Structure

```text
banking-support-fraud-intelligence/
├── app.py                              # Streamlit 4-tab interactive dashboard
├── train_pipeline.py                   # End-to-end DB seeding, training, FAISS indexing & eval
├── generate_ppt.py                     # Generates Capstone PowerPoint deck (.pptx)
├── requirements.txt                    # Python dependencies
├── .env.example                        # Optional LLM API key template
├── data/raw/                           # Dataset CSVs, JSON Q&A, and 4 banking policy .txt files
├── src/
│   ├── config.py                       # Paths, categories, risk badges
│   ├── database.py                     # Normalized SQLite schema, indexes, pagination, backups
│   ├── nlp_engine.py                   # Intent classifier & sentiment/urgency detector
│   ├── rag_engine.py                   # FAISS IndexFlatIP retriever & grounded generator
│   ├── fraud_model.py                  # XGBoost / Random Forest / LogReg fraud classifier
│   ├── action_engine.py                # Risk tiering & RBI SOP action recommender
│   └── utils.py                        # Currency extractor, text sanitizer, logger
├── models/                             # Saved models, FAISS index & pipeline_metrics.json
├── db/                                 # SQLite database & backups/
├── tests/test_pipeline.py              # Unit & integration test suite
└── docs/
    ├── THEORY_AND_TECHNICAL_GUIDE.md   # Theory + Tech deep dive & Viva Q&A
    └── Banking_AI_Support_Fraud_Intelligence.pptx
```

---

## Verified Benchmark Results

- **NLP Intent Classification**:
  - 5-Fold Stratified CV Accuracy: **100.0%**
  - 5-Fold GroupKFold (Unseen Ticket Templates): **61.0%**
  - Unseen Q&A Benchmark (`04_qa_pairs.json`, 20 queries): **100.0% Accuracy / 1.000 Weighted F1**
- **FAISS RAG Retrieval** (`04_qa_pairs.json` ground truth):
  - **Recall@1:** 90.0% | **Recall@3:** 95.0% | **Recall@5:** 100.0% | **MRR:** 0.9375
- **Fraud ML (XGBoost / Random Forest / LogReg)**:
  - **ROC-AUC:** 1.000 | **PR-AUC:** 1.000 | **F1-Score:** 1.000 (`[[351, 0], [0, 49]]` test split)

---

## Run Instructions (Command Prompt / PowerShell)

```bash
# 1. Navigate into project directory
cd banking-support-fraud-intelligence

# 2. (Optional) Create & activate virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Seed SQLite DB, train NLP/Fraud ML models, build FAISS index & evaluate
python train_pipeline.py

# 5. Run unit & integration tests
python -m unittest discover -s tests -v

# 6. (Optional) Regenerate the Capstone PowerPoint deck
python generate_ppt.py

# 7. Launch the Streamlit Dashboard
streamlit run app.py
```

---

## Documentation & Presentation

- **Capstone Presentation:** [Banking_AI_Support_Fraud_Intelligence.pptx](docs/Banking_AI_Support_Fraud_Intelligence.pptx)
- **Theory, Technical Deep Dive & Viva Q&A:** [THEORY_AND_TECHNICAL_GUIDE.md](docs/THEORY_AND_TECHNICAL_GUIDE.md)
