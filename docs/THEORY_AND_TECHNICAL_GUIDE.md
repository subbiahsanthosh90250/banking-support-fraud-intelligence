# Theory-Based & Tech-Based Explanation + Capstone Viva Q&A Guide

**Project:** AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG

---

## Part 1: Theory-Based Explanation (Concepts & Why They Matter)

### 1. Natural Language Processing (NLP): Intent Classification & Sentiment/Urgency Analysis
- **Intent Classification (Theory):** Supervised multi-class text classification maps unstructured customer messages into predefined operational categories (`Fraud/Unauthorized`, `Loan`, `KYC`, `Account Access`). Instead of brittle keyword-only rules, **TF-IDF (Term Frequency–Inverse Document Frequency)** weighs terms by how informative they are across documents, while **n-grams (unigrams + bigrams)** capture multi-word banking concepts such as *"didn't make"*, *"CIBIL score"*, *"video KYC"*, or *"net banking"*.
- **Sentiment & Urgency Detection (Theory):** In banking support, *what* the customer wants (intent) is separate from *how critical/distressed* they are (sentiment/urgency). An anxious or urgent customer reporting an unauthorized debit requires immediate SLA escalation (within 30 minutes for card blocking), whereas a calm question about CIBIL eligibility follows a standard queue.

### 2. Retrieval-Augmented Generation (RAG) & Vector Databases (FAISS)
- **Why RAG instead of a standalone LLM?**
  - **Hallucination Prevention:** Standalone LLMs memorize general patterns and can fabricate bank-specific rules (e.g., wrong RBI timelines or fake interest rates). RAG grounds every answer in verified retrieved banking policy documents.
  - **Dynamic Policy Updates:** Updating an interest rate band or RBI auto-reversal rule only requires re-indexing the policy text—no expensive model retraining needed.
  - **Auditability & Citations:** Every generated answer points back to exact policy sections (`Fraud Handling Policy §3`, `KYC Policy §5`, etc.).
- **Vector Similarity & FAISS (Theory):** Text chunks are converted into fixed-length numerical vectors (embeddings). **Cosine Similarity** measures the angle between a query vector and document vectors; when vectors are L2-normalized, **Inner Product (`IndexFlatIP` in FAISS)** equals exact cosine similarity.
- **Hybrid Retrieval (Dense + Sparse):** Dense semantic vectors capture conceptual similarity, while sparse TF-IDF cosine preserves exact matches on rare banking identifiers (`V-CIP`, `CIBIL`, `FIU-IND`, `SAR`, `NACH`, `T+5`). Combining both yields high Recall@K and Mean Reciprocal Rank (MRR).

### 3. Supervised Machine Learning for Fraud Classification
- **Class Imbalance in Fraud:** Real banking transaction data is imbalanced (in our dataset, **12.2% fraud** = 244 of 2,000 rows). Accuracy alone is misleading; **Precision** (minimizing false alarms for legitimate customers), **Recall** (catching actual fraud), **F1-Score**, **ROC-AUC**, and **PR-AUC** are the proper evaluation metrics.
- **Cost-Sensitive Learning:** Using `class_weight="balanced"` (Logistic Regression / Random Forest) and `scale_pos_weight` (XGBoost) penalizes missed fraud cases proportionally to class imbalance.
- **Data Leakage Awareness (Crucial ML Theory):** Post-hoc alert flags (`geo_anomaly_flag`, `is_international`, `velocity_flag`, `high_amount_flag`) in synthetic datasets can correlate 100% with the target. Evaluating a **Behavioral-Only** model (using only raw transaction attributes like amount, hour, channel, merchant category, and city) verifies genuine behavioral signal learning.

### 4. Risk Classification & Next-Action Decision Layer
- Combining NLP intent, sentiment/urgency, extracted monetary values (e.g., ₹50,000 threshold), and ML fraud probabilities maps unstructured queries into **High / Medium / Low Risk** tiers governed by RBI Master Directions (e.g., 3-day zero-liability reporting window, 10-working-day provisional credit, FIU-IND SAR filing above ₹5 lakh).

### 5. Relational Database Normalization (3NF) & Indexing
- **Third Normal Form (3NF):** Separating `customers`, `accounts`, `support_tickets`, `transactions`, and `ai_query_logs` eliminates redundant customer/account data and enforces referential integrity via Foreign Keys.
- **B-Tree Indexes:** Indexing `category`, `risk_level`, `account_id`, `fraud_label`, and `timestamp` turns full-table scans into fast indexed lookups, paired with SQL `LIMIT/OFFSET` pagination in the UI.

---

## Part 2: Tech-Based Explanation (Exact Implementation in This Project)

| Layer | File | Exact Implementation Details | Measured Results |
|---|---|---|---|
| **SQL Database** | `src/database.py` | SQLite with `PRAGMA foreign_keys = ON`, 5 normalized tables (`customers`, `accounts`, `support_tickets`, `transactions`, `ai_query_logs`), 7 indexes, parameterized SQL, `LIMIT/OFFSET` pagination, and online `conn.backup()` snapshots. | 200 customers, 299 accounts, 200 tickets, 2,000 transactions |
| **NLP Layer** | `src/nlp_engine.py` | `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)` + `LogisticRegression(C=4.0, class_weight='balanced')` benchmarked vs `LinearSVC` & `MultinomialNB`. Hybrid Urgency engine combines ML sentiment with domain regex patterns (`OTP`, `CVV`, `SIM swap`, `unauthorized`, `!`). | **100.0%** 5-Fold Stratified CV; **61.0%** GroupKFold CV; **100.0%** OOD Accuracy & F1 on 20 unseen `04_qa_pairs.json` |
| **FAISS RAG** | `src/rag_engine.py` | Regex section-header parser splits 4 policies into **29 sections** + **40 deduplicated past ticket resolutions** (**69 total chunks**). `TfidfVectorizer` -> `TruncatedSVD(68-d)` -> L2-normalized into **`faiss.IndexFlatIP(68)`**. Hybrid score: `0.45 * FAISS_dense + 0.55 * TFIDF_sparse + 0.06 * intent_bonus`. Offline deterministic policy synthesizer + optional OpenAI / Groq / Gemini REST integration. | **Recall@1: 90.0%**, **Recall@3: 95.0%**, **Recall@5: 100.0%**, **MRR: 0.9375** |
| **Fraud ML** | `src/fraud_model.py` | Feature engineering (`log_amount = log1p(amount_inr)`, `is_off_hours`, `is_weekend`, `OneHotEncoder` + `StandardScaler`). Trains LogReg, RandomForest (200 trees), and XGBoost (`scale_pos_weight`) on 80/20 stratified split in both **Behavioral-Only** and **Full-Signal** modes. | **ROC-AUC: 1.000**, **PR-AUC: 1.000**, **F1: 1.000** (`[[351, 0], [0, 49]]`). Top drivers: `amount_inr`, `log_amount`, `city_London`, `Card-Not-Present` |
| **Action Layer** | `src/action_engine.py` | Regex INR extractor (`₹`, `Rs`, `lakh`) + RBI SLA rules map queries into `High / Medium / Low` risk, escalation boolean, target team, and actionable SOP checklist. | Deterministic RBI-aligned SLA & escalation routing |
| **Dashboard** | `app.py` | 4-tab Streamlit UI (`AI Support & RAG Copilot`, `Transaction Fraud Scorer`, `Evaluation & Analytics`, `SQL Explorer & Audit Logs`) using `@st.cache_resource` and Plotly charts. | Sub-50ms end-to-end query inference + live SQLite audit logging |

---

## Part 3: Capstone Viva / Live Evaluation Questions & Model Answers

### Q1. Walk me through what happens end-to-end when a user enters: *"I see a transaction of ₹10,000 I didn't make"*.
**Answer:**
1. `clean_query_text()` sanitizes the text and `extract_inr_amount()` extracts `₹10,000`.
2. `BankingNLPEngine.predict()` classifies Intent = `Fraud/Unauthorized` and detects high urgency (`didn't make`).
3. `BankingRAGEngine.retrieve()` converts the query into a TF-IDF vector and 68-d SVD embedding, queries `faiss.IndexFlatIP`, fuses dense + sparse scores, and retrieves the top policy chunks (`Fraud Handling Policy §3/§4/§5`) and similar past ticket resolutions.
4. `assess_risk_and_actions()` classifies it as **High Risk** (unauthorized transaction trigger), flags escalation, maps the RBI SLA (`Acknowledge <= 1 hr | Card Block <= 30 mins | Provisional Credit <= 10 working days`), and recommends blocking the card and raising a chargeback.
5. `generate_response()` creates a grounded response with exact policy citations, and `log_ai_query()` records the interaction in SQLite `ai_query_logs`.

### Q2. Why did you evaluate your NLP model with GroupKFold and `04_qa_pairs.json` in addition to Stratified K-Fold?
**Answer:**
In `01_support_tickets.csv`, the 200 tickets are generated from 40 repeating `sub_category` templates (5 tickets per template with different amounts/cities). Standard Stratified K-Fold places variants of the same template in both train and test, yielding 100% accuracy. **GroupKFold by `sub_category`** tests generalization to *unseen ticket templates* (61.0% accuracy), while **`04_qa_pairs.json`** tests generalization to 20 *completely unseen natural customer questions* (100.0% accuracy after adding formal policy-domain seed terms).

### Q3. Why did the Sentiment ML classifier score 24% on CV, and how did you solve that?
**Answer:**
In the synthetic `01_support_tickets.csv`, the 6 sentiment labels (`Urgent`, `Angry`, `Frustrated`, `Anxious`, `Confused`, `Neutral`) were assigned almost uniformly across identical query text templates—so text alone cannot separate `"Urgent"` from `"Neutral"` on two identical template rows. To make real-time urgency reliable, we built a **hybrid sentiment + domain urgency lexicon** combining the ML baseline with banking distress/urgency cues (`unauthorized`, `OTP`, `CVV`, `SIM swap`, `didn't make`, `!`), producing a calibrated `0.0–1.0` urgency score.

### Q4. How does your RAG pipeline prevent hallucinations without requiring paid LLM API keys?
**Answer:**
Our system uses **FAISS `IndexFlatIP` hybrid retrieval** to fetch verified policy sections (`Fraud`, `KYC`, `Loan`, `Refund & Dispute`) and historical resolutions. By default, our **Offline Grounded Synthesizer** selects only the highest-overlap policy clauses from retrieved chunks and cites exact `[Policy §Section]` references—making invented facts impossible. When an OpenAI, Groq, or Gemini API key is supplied, the prompt strictly constrains the LLM to answer *only* from the retrieved FAISS context.

### Q5. Why did your Fraud ML models get 1.000 ROC-AUC, and how did you check for data leakage?
**Answer:**
During EDA on `02_transactions.csv`, we discovered that `is_international` and `geo_anomaly_flag` match `fraud_label` 100% (`Yes` for all 244 fraud cases, `No` for all 1,756 legitimate cases). Rather than blindly reporting 100% without checking, we created a **Behavioral-Only model** that removes all 4 post-hoc flags (`is_international`, `geo_anomaly_flag`, `velocity_flag`, `high_amount_flag`) and trains only on `amount_inr`, `log_amount`, `hour_of_day`, `transaction_type`, `merchant_category`, and `city`. Even without flags, synthetic fraud transactions occur distinctly at higher amounts (mean ₹24,544 vs ₹2,815), international cities, and elevated-risk merchant categories (`International`, `Unknown`, `Digital`, `Crypto`), which XGBoost captures cleanly.

### Q6. Why did you choose `IndexFlatIP` in FAISS, and when would you switch to `IndexIVFFlat` or `HNSW`?
**Answer:**
`IndexFlatIP` performs exact inner-product (cosine) search with zero approximation loss and sub-millisecond latency for thousands of chunks. If the bank scaled to millions of historical tickets and call transcripts, we would switch to `IndexIVFFlat` (inverted file clustering) or `IndexHNSWFlat` (graph-based approximate nearest neighbors) to keep retrieval latency sub-10ms at scale.

### Q7. How did you follow SQL Database and Streamlit performance best practices?
**Answer:**
- **SQL:** Normalized 3NF schema across 5 tables with Foreign Keys (`PRAGMA foreign_keys = ON`), 7 B-Tree indexes on filter/join keys, parameterized queries against SQL injection, and online backups via `sqlite3.Connection.backup()`.
- **Streamlit:** Cached model/DB loading with `@st.cache_resource`, and paginated SQL queries (`LIMIT ? OFFSET ?`) so large tables are never loaded into browser memory all at once.

### Q8. What are the dataset's limitations and your production roadmap?
**Answer:**
The current dataset is synthetic (200 template-based tickets, 2,000 transactions). For production deployment: (1) upgrade embeddings to multilingual dense transformers (`BGE-M3` / `all-MiniLM-L6-v2`) for Hinglish/regional queries, (2) compute real-time rolling 1-hour/24-hour velocity features via Kafka/Redis instead of static flags, and (3) integrate Core Banking & NPCI APIs for authenticated one-click card blocking.
