"""RAG Pipeline: Policy & ticket chunking, FAISS vector indexing, and grounded response generation."""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import MODELS_DIR, POLICY_FILES, QA_PAIRS_JSON, TICKETS_CSV
from src.utils import clean_query_text, get_logger

logger = get_logger(__name__)


def parse_policy_sections(policy_name: str, file_path: Path) -> List[Dict[str, Any]]:
    """Split a banking policy document into structured section-level chunks."""
    text = file_path.read_text(encoding="utf-8")
    lines = [line.rstrip() for line in text.splitlines()]
    header = " | ".join(lines[:3]).strip()

    chunks: List[Dict[str, Any]] = []
    current_section = "Overview"
    buffer: List[str] = []

    section_pattern = re.compile(r"^(\d+\.\s+[A-Z0-9\s/&,()-]+)$")

    for line in lines[3:]:
        stripped = line.strip()
        if not stripped:
            continue
        if section_pattern.match(stripped):
            if buffer:
                chunk_text = f"{policy_name} — {current_section}\n" + "\n".join(buffer)
                chunks.append(
                    {
                        "doc_id": f"{policy_name}::{current_section}",
                        "source_name": policy_name,
                        "section": current_section,
                        "doc_type": "policy",
                        "category": _infer_policy_category(policy_name),
                        "text": chunk_text,
                        "raw_body": "\n".join(buffer),
                    }
                )
            current_section = stripped
            buffer = []
        else:
            buffer.append(stripped)

    if buffer:
        chunk_text = f"{policy_name} — {current_section}\n" + "\n".join(buffer)
        chunks.append(
            {
                "doc_id": f"{policy_name}::{current_section}",
                "source_name": policy_name,
                "section": current_section,
                "doc_type": "policy",
                "category": _infer_policy_category(policy_name),
                "text": chunk_text,
                "raw_body": "\n".join(buffer),
            }
        )

    logger.info("Parsed %d sections from %s (%s)", len(chunks), policy_name, header)
    return chunks


def _infer_policy_category(policy_name: str) -> str:
    """Map policy document names to standardized intent categories."""
    lower = policy_name.lower()
    if "fraud" in lower or "refund" in lower or "dispute" in lower:
        return "Fraud/Unauthorized"
    if "kyc" in lower:
        return "KYC"
    if "loan" in lower:
        return "Loan"
    return "Account Access"


def load_unique_ticket_cases(tickets_csv: Path = TICKETS_CSV) -> List[Dict[str, Any]]:
    """Extract deduplicated past ticket case templates for case-based retrieval."""
    df = pd.read_csv(tickets_csv)
    grouped = df.groupby(["category", "sub_category"], as_index=False).first()
    cases: List[Dict[str, Any]] = []
    for _, row in grouped.iterrows():
        query_sample = str(row["query_text"])
        resolution_sample = str(row["resolution_text"])
        cases.append(
            {
                "doc_id": f"Case::{row['ticket_id']}",
                "source_name": f"Past Case ({row['ticket_id']})",
                "section": str(row["category"]),
                "doc_type": "past_ticket",
                "category": str(row["category"]),
                "risk_level": str(row["risk_level"]),
                "text": (
                    f"Historical Ticket Case ({row['category']} | Risk: {row['risk_level']})\n"
                    f"Customer Query: {query_sample}\n"
                    f"Agent Resolution: {resolution_sample}"
                ),
                "raw_body": resolution_sample,
            }
        )
    logger.info("Loaded %d unique past ticket cases for RAG corpus", len(cases))
    return cases


class BankingRAGEngine:
    """FAISS-backed hybrid vector retriever and grounded response generator."""

    def __init__(self) -> None:
        """Initialize empty FAISS index and retrieval components."""
        self.documents: List[Dict[str, Any]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.sparse_matrix: Any = None
        self.faiss_index: faiss.IndexFlatIP | None = None
        self.eval_metrics: Dict[str, Any] = {}

    def build_index(
        self,
        policy_files: Dict[str, Path] = POLICY_FILES,
        tickets_csv: Path = TICKETS_CSV,
        qa_json: Path = QA_PAIRS_JSON,
    ) -> Dict[str, Any]:
        """Ingest policies and ticket cases, build FAISS index, and benchmark retrieval."""
        docs: List[Dict[str, Any]] = []
        for name, path in policy_files.items():
            docs.extend(parse_policy_sections(name, path))
        docs.extend(load_unique_ticket_cases(tickets_csv))

        self.documents = docs
        corpus = [d["text"] for d in docs]

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            max_features=8000,
        )
        self.sparse_matrix = self.vectorizer.fit_transform(corpus)

        n_components = min(96, len(docs) - 1, self.sparse_matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(16, n_components), random_state=42)
        dense_vectors = self.svd.fit_transform(self.sparse_matrix).astype("float32")
        faiss.normalize_L2(dense_vectors)

        self.faiss_index = faiss.IndexFlatIP(dense_vectors.shape[1])
        self.faiss_index.add(dense_vectors)

        self.eval_metrics = self.evaluate_retrieval(qa_json)
        self.eval_metrics["total_indexed_chunks"] = len(docs)
        self.eval_metrics["policy_chunks"] = sum(
            1 for d in docs if d["doc_type"] == "policy"
        )
        self.eval_metrics["past_case_chunks"] = sum(
            1 for d in docs if d["doc_type"] == "past_ticket"
        )
        self.eval_metrics["embedding_dim"] = int(dense_vectors.shape[1])
        logger.info("Built FAISS RAG index: %s", self.eval_metrics)
        return self.eval_metrics

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        intent_hint: Optional[str] = None,
        doc_type_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-K policy/case chunks using FAISS dense + TF-IDF hybrid scoring."""
        if (
            self.vectorizer is None
            or self.svd is None
            or self.faiss_index is None
            or self.sparse_matrix is None
        ):
            raise RuntimeError("RAG index is not built or loaded.")

        cleaned = clean_query_text(query)
        if not cleaned:
            return []

        q_sparse = self.vectorizer.transform([cleaned])
        q_dense = self.svd.transform(q_sparse).astype("float32")
        faiss.normalize_L2(q_dense)

        # Search all documents via FAISS IndexFlatIP, then fuse with sparse similarity
        n_total = len(self.documents)
        dense_scores_raw, dense_indices = self.faiss_index.search(q_dense, n_total)
        dense_score_map = {
            int(idx): float(score)
            for idx, score in zip(dense_indices[0], dense_scores_raw[0])
            if idx >= 0
        }
        sparse_scores = cosine_similarity(q_sparse, self.sparse_matrix).flatten()

        ranked: List[Dict[str, Any]] = []
        for idx, doc in enumerate(self.documents):
            if doc_type_filter and doc["doc_type"] != doc_type_filter:
                continue
            d_score = max(0.0, dense_score_map.get(idx, 0.0))
            s_score = max(0.0, float(sparse_scores[idx]))
            intent_bonus = (
                0.06 if (intent_hint and doc.get("category") == intent_hint) else 0.0
            )
            hybrid_score = 0.45 * d_score + 0.55 * s_score + intent_bonus
            ranked.append(
                {
                    **doc,
                    "score": round(float(hybrid_score), 4),
                    "dense_score": round(d_score, 4),
                    "lexical_score": round(s_score, 4),
                }
            )

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    def evaluate_retrieval(self, qa_json: Path = QA_PAIRS_JSON) -> Dict[str, float]:
        """Benchmark policy retrieval Recall@1, Recall@3, Recall@5, and MRR on Q&A pairs."""
        with open(qa_json, "r", encoding="utf-8") as f:
            qa_data = json.load(f)

        hits_1, hits_3, hits_5 = 0, 0, 0
        reciprocal_ranks: List[float] = []

        for item in qa_data:
            question = item["question"]
            ref = item["policy_ref"].lower()
            expected_doc = self._map_policy_ref_to_source(ref)

            results = self.retrieve(
                question, top_k=5, doc_type_filter="policy"
            )
            sources = [r["source_name"].lower() for r in results]

            rank = None
            for idx, src in enumerate(sources, start=1):
                if expected_doc in src or (
                    "account" in expected_doc and ("kyc" in src or "fraud" in src)
                ):
                    rank = idx
                    break

            if rank is not None:
                reciprocal_ranks.append(1.0 / rank)
                if rank <= 1:
                    hits_1 += 1
                if rank <= 3:
                    hits_3 += 1
                if rank <= 5:
                    hits_5 += 1
            else:
                reciprocal_ranks.append(0.0)

        total = max(len(qa_data), 1)
        return {
            "recall_at_1": round(hits_1 / total, 4),
            "recall_at_3": round(hits_3 / total, 4),
            "recall_at_5": round(hits_5 / total, 4),
            "mrr": round(float(np.mean(reciprocal_ranks)), 4),
        }

    @staticmethod
    def _map_policy_ref_to_source(policy_ref: str) -> str:
        """Map Q&A policy reference text to normalized policy document name."""
        if "fraud" in policy_ref:
            return "fraud handling policy"
        if "kyc" in policy_ref:
            return "kyc policy"
        if "loan" in policy_ref:
            return "loan processing policy"
        if "refund" in policy_ref or "dispute" in policy_ref:
            return "refund & dispute policy"
        return "policy"

    def generate_response(
        self,
        query: str,
        intent: str,
        sentiment: str,
        risk_level: str,
        suggested_actions: List[str],
        retrieved_docs: List[Dict[str, Any]],
        llm_provider: str = "Offline Grounded Synthesizer",
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate a context-aware, policy-grounded customer support response."""
        context_block = "\n\n".join(
            f"[{d['source_name']} | {d['section']}]\n{d['raw_body']}"
            for d in retrieved_docs
        )

        if llm_provider != "Offline Grounded Synthesizer" and api_key:
            llm_text = self._call_external_llm(
                provider=llm_provider,
                api_key=api_key,
                query=query,
                intent=intent,
                sentiment=sentiment,
                risk_level=risk_level,
                suggested_actions=suggested_actions,
                context_block=context_block,
            )
            if llm_text:
                return {"response_text": llm_text, "generation_mode": llm_provider}

        # Deterministic offline grounded synthesis (zero hallucination)
        opening = self._build_empathetic_opening(intent, sentiment, risk_level)
        policy_docs = [d for d in retrieved_docs if d["doc_type"] == "policy"]
        case_docs = [d for d in retrieved_docs if d["doc_type"] == "past_ticket"]

        guidance_lines: List[str] = []
        if policy_docs:
            top_policy = policy_docs[0]
            relevant_bullets = self._select_salient_lines(
                query, top_policy["raw_body"], max_lines=4
            )
            guidance_lines.append(
                f"**Applicable Bank Policy ({top_policy['source_name']} — {top_policy['section']}):**"
            )
            for bullet in relevant_bullets:
                guidance_lines.append(f"- {bullet}")

        if case_docs:
            top_case = case_docs[0]
            guidance_lines.append(
                f"\n**Resolution Protocol from Similar Resolved Case ({top_case['source_name']}):**"
            )
            guidance_lines.append(f"- {top_case['raw_body']}")

        if suggested_actions:
            guidance_lines.append("\n**Immediate Next Steps:**")
            for act in suggested_actions[:4]:
                guidance_lines.append(f"- {act}")

        citations = ", ".join(
            f"{d['source_name']} ({d['section']})" for d in retrieved_docs[:3]
        )
        response_text = (
            f"{opening}\n\n"
            + "\n".join(guidance_lines)
            + f"\n\n*Grounded Sources: {citations}*"
        )
        return {
            "response_text": response_text,
            "generation_mode": "Offline Grounded Synthesizer (FAISS)",
        }

    @staticmethod
    def _build_empathetic_opening(intent: str, sentiment: str, risk_level: str) -> str:
        """Select a compliant, empathetic opening aligned with bank communication rules."""
        if intent == "Fraud/Unauthorized" or risk_level == "High":
            return (
                "We understand how concerning this situation is, and your account security "
                "is our highest priority. We have immediately flagged your request under "
                f"**{risk_level} Risk** handling so protective action can begin right away."
            )
        if sentiment in {"Angry", "Frustrated", "Anxious"}:
            return (
                "Thank you for reaching out to us, and we sincerely apologize for the "
                "inconvenience you have experienced. Here is the exact policy-verified "
                "guidance and resolution path for your request:"
            )
        return (
            "Thank you for contacting Banking Customer Support. Based on our verified "
            "banking policies and prior resolution guidelines, here are the details for your query:"
        )

    @staticmethod
    def _select_salient_lines(query: str, body: str, max_lines: int = 4) -> List[str]:
        """Rank policy lines by token overlap with the customer query to avoid noise."""
        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        lines = [line.strip("- ").strip() for line in body.splitlines() if line.strip()]
        if len(lines) <= max_lines:
            return lines

        scored = []
        for idx, line in enumerate(lines):
            line_tokens = set(re.findall(r"[a-z0-9]+", line.lower()))
            overlap = len(query_tokens & line_tokens)
            scored.append((overlap, -idx, line))
        scored.sort(reverse=True)
        selected = [item[2] for item in scored[:max_lines]]
        return selected

    @staticmethod
    def _call_external_llm(
        provider: str,
        api_key: str,
        query: str,
        intent: str,
        sentiment: str,
        risk_level: str,
        suggested_actions: List[str],
        context_block: str,
    ) -> Optional[str]:
        """Call an optional external LLM API (OpenAI / Groq / Gemini) with strict RAG grounding."""
        system_prompt = (
            "You are a senior Indian retail banking support specialist. Answer ONLY using "
            "the provided verified policy context and past resolution records. Do not invent "
            "interest rates, SLA timelines, or policies not present in the context. "
            "Use an empathetic, concise tone and cite policy sections."
        )
        user_prompt = (
            f"Customer Query: {query}\n"
            f"Detected Intent: {intent} | Sentiment: {sentiment} | Risk Level: {risk_level}\n"
            f"Recommended Actions: {', '.join(suggested_actions)}\n\n"
            f"Retrieved Policy & Case Context:\n{context_block}\n\n"
            "Draft a clear, helpful customer response with bulleted next steps and policy citations."
        )
        try:
            if provider == "OpenAI (GPT-4o-mini)":
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.2,
                    },
                    timeout=20,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

            if provider == "Groq (Llama-3.3-70B)":
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "llama-3.3-70b-versatile",
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.2,
                    },
                    timeout=20,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

            if provider == "Google Gemini (2.5 Flash)":
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/"
                    f"models/gemini-2.5-flash:generateContent?key={api_key}"
                )
                resp = requests.post(
                    url,
                    json={
                        "contents": [
                            {"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}
                        ]
                    },
                    timeout=20,
                )
                resp.raise_for_status()
                return (
                    resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                )
        except Exception as exc:
            logger.warning("External LLM call failed (%s), falling back to offline synthesizer: %s", provider, exc)
        return None

    def save(self, models_dir: Path = MODELS_DIR) -> Path:
        """Persist FAISS index, vectorizer, SVD, and document store to disk."""
        if self.faiss_index is None:
            raise RuntimeError("Cannot save uninitialized RAG index.")
        models_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = models_dir / "banking_rag.faiss"
        meta_path = models_dir / "rag_store.joblib"
        faiss.write_index(self.faiss_index, str(faiss_path))
        joblib.dump(
            {
                "documents": self.documents,
                "vectorizer": self.vectorizer,
                "svd": self.svd,
                "sparse_matrix": self.sparse_matrix,
                "eval_metrics": self.eval_metrics,
            },
            meta_path,
        )
        logger.info("Saved FAISS index to %s and RAG metadata to %s", faiss_path, meta_path)
        return faiss_path

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "BankingRAGEngine":
        """Load persisted FAISS index and RAG metadata from disk."""
        faiss_path = models_dir / "banking_rag.faiss"
        meta_path = models_dir / "rag_store.joblib"
        engine = cls()
        engine.faiss_index = faiss.read_index(str(faiss_path))
        meta = joblib.load(meta_path)
        engine.documents = meta["documents"]
        engine.vectorizer = meta["vectorizer"]
        engine.svd = meta["svd"]
        engine.sparse_matrix = meta["sparse_matrix"]
        engine.eval_metrics = meta.get("eval_metrics", {})
        return engine
