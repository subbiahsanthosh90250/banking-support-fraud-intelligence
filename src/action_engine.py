"""Risk Classification & Action Recommendation Layer aligned with Banking SOPs."""

import re
from typing import Any, Dict, List, Optional

from src.utils import extract_inr_amount


def assess_risk_and_actions(
    query_text: str,
    intent: str,
    sentiment: str,
    urgency_score: float,
    txn_fraud_prob: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify overall operational risk (High/Medium/Low) and recommend SOP actions.

    Thresholds follow Fraud Handling Policy §5, KYC Policy §6, and Loan Policy §6.
    """
    lower = query_text.lower()
    amount = extract_inr_amount(query_text)

    critical_fraud_triggers = [
        r"\bunauthorized\b",
        r"\bdidn'?t make\b",
        r"\bwithout my (?:knowledge|consent|permission)\b",
        r"\botp\b",
        r"\bcvv\b",
        r"\bsim swap\b",
        r"\bphishing\b",
        r"\bvishing\b",
        r"\bskimming\b",
        r"\bmultiple small transactions\b",
        r"\batm withdrawal\b.*\bbut i'?m in\b",
        r"\bstolen\b",
        r"\btakeover\b",
    ]
    medium_fraud_triggers = [
        r"\bunknown merchant\b",
        r"\bdebited\b.*\bdidn'?t shop\b",
        r"\bmerchant dispute\b",
        r"\bchargeback\b",
        r"\bfailed\b",
    ]
    low_dispute_triggers = [
        r"\bduplicate charge\b",
        r"\bsubscription\b",
        r"\bauto-?reversal\b",
    ]

    risk_level = "Low"
    risk_score = 0.25
    actions: List[str] = []
    sla_timeline = "Standard SLA: Resolution within 3-5 working days"
    escalate = False
    target_team = "Frontline Customer Support"
    reasons: List[str] = []

    if intent == "Fraud/Unauthorized":
        has_critical = any(re.search(p, lower) for p in critical_fraud_triggers)
        has_medium = any(re.search(p, lower) for p in medium_fraud_triggers)
        has_low_dispute = any(re.search(p, lower) for p in low_dispute_triggers)

        if has_critical or (amount and amount >= 50000) or (txn_fraud_prob and txn_fraud_prob >= 0.7):
            risk_level = "High"
            risk_score = 0.92
            escalate = True
            target_team = "Fraud Risk & Security Operations Team"
            sla_timeline = (
                "Acknowledge <= 1 hr | Card/Account Block <= 30 mins | "
                "Provisional Credit <= 10 working days (RBI Zero-Liability)"
            )
            reasons.append("Critical fraud/account-takeover indicator detected")
            if amount:
                reasons.append(f"Disputed amount detected: ₹{amount:,.0f}")
            actions = [
                "Block affected debit/credit card or suspend net/mobile banking immediately",
                "Raise formal fraud dispute & initiate chargeback / NPCI complaint within 24 hrs",
                "Escalate ticket to Fraud Risk Team within 1 hour with transaction logs",
                "Reset net banking & UPI credentials; advise customer on RBI 3-day zero-liability window",
            ]
            if amount and amount >= 500000:
                actions.append("File Suspicious Activity Report (SAR) with FIU-IND (amount > ₹5L)")
        elif has_medium or (amount and 10000 <= amount < 50000) or (txn_fraud_prob and txn_fraud_prob >= 0.35):
            risk_level = "Medium"
            risk_score = 0.62
            target_team = "Senior Dispute Resolution Agent"
            sla_timeline = (
                "Acknowledge <= 1 hr | Provisional Credit <= 10 working days | "
                "Final Resolution <= 45 working days"
            )
            reasons.append("Merchant/unrecognized debit dispute requiring senior review")
            actions = [
                "Verify transaction trail and merchant acquirer details",
                "Raise chargeback dispute and apply provisional credit (if amount > ₹1,000)",
                "Share unique complaint reference number and provide 7-day progress updates",
            ]
        elif has_low_dispute:
            risk_level = "Low"
            risk_score = 0.32
            target_team = "Refund & Dispute Desk"
            sla_timeline = "Auto-reversal T+1 to T+5 days | Duplicate refund <= 3 business days"
            reasons.append("Duplicate charge or recurring subscription cancellation request")
            actions = [
                "Confirm duplicate/mandate entry with payment processor",
                "Cancel unauthorized recurring mandate and initiate refund within 3 business days",
            ]
        else:
            risk_level = "Medium"
            risk_score = 0.55
            target_team = "Senior Support Agent"
            sla_timeline = "Investigation <= 30-45 working days | Updates every 7 days"
            reasons.append("General fraud/dispute inquiry requiring verification")
            actions = [
                "Verify customer identity and affected transaction ID",
                "Issue dispute reference number and monitor account for anomalies",
            ]

    elif intent == "KYC":
        if any(k in lower for k in ["restricted", "freeze", "frozen", "blocked", "fiu"]):
            risk_level = "Medium"
            risk_score = 0.65
            escalate = True
            target_team = "KYC & AML Compliance Desk"
            sla_timeline = "Verification <= 48 hours | Restriction review priority"
            reasons.append("Account restriction / freeze due to pending KYC compliance")
            actions = [
                "Verify submitted OVD (Aadhaar/PAN) status in KYC compliance queue",
                "Escalate to Compliance Desk if documents pending > 48 hours",
                "Guide customer on appeal/reactivation if freeze > 6 months",
            ]
        elif any(k in lower for k in ["mismatch", "affidavit", "gazette"]):
            risk_level = "Medium"
            risk_score = 0.52
            target_team = "Branch KYC Verification Officer"
            sla_timeline = "Name/profile update processed within 5 working days"
            reasons.append("Identity document discrepancy requiring physical verification")
            actions = [
                "Request gazette notification or court affidavit at nearest branch",
                "Update masked Aadhaar/OVD record within 5 working days",
            ]
        else:
            risk_level = "Low"
            risk_score = 0.24
            target_team = "KYC Onboarding & V-CIP Support"
            sla_timeline = "V-CIP link dispatched immediately | Standard KYC <= 48 hours"
            reasons.append("Standard KYC document checklist or V-CIP troubleshooting")
            actions = [
                "Share OVD checklist (Aadhaar + PAN + photograph)",
                "Send fresh V-CIP video verification link or suggest branch fallback",
            ]

    elif intent == "Loan":
        if any(k in lower for k in ["lost my job", "moratorium", "restructur", "default", "cannot pay"]):
            risk_level = "High"
            risk_score = 0.80
            escalate = True
            target_team = "Credit Restructuring & Relationship Manager"
            sla_timeline = "Priority RM outreach within 24 hours"
            reasons.append("Financial hardship / EMI moratorium restructuring request")
            actions = [
                "Initiate RBI-compliant loan restructuring evaluation",
                "Collect employment separation letter and connect to Relationship Manager",
                "Assess up to 3-month EMI moratorium eligibility",
            ]
        elif any(k in lower for k in ["rejected", "disburs", "delay", "nach"]):
            risk_level = "Medium"
            risk_score = 0.50
            target_team = "Retail Credit Operations"
            sla_timeline = "Rejection reason letter <= 3 working days | NACH credit <= 48 hrs"
            reasons.append("Loan disbursement delay or rejection resolution")
            actions = [
                "Check NACH mandate / credit appraisal stage in Loan Origination System",
                "Provide specific eligibility feedback or co-applicant guidance",
            ]
        else:
            risk_level = "Low"
            risk_score = 0.22
            target_team = "Retail Loan Advisory"
            sla_timeline = "Personal Loan: 3-5 days | Home Loan: 15-21 days | No-Dues: 7 days"
            reasons.append("Standard loan product, CIBIL, or foreclosure inquiry")
            actions = [
                "Share CIBIL & income eligibility criteria and required document checklist",
                "Clarify RBI zero foreclosure charges on floating-rate loans",
            ]

    else:  # Account Access
        if any(k in lower for k in ["hacked", "someone else", "unauthorized login", "sim"]):
            risk_level = "High"
            risk_score = 0.88
            escalate = True
            target_team = "Cybersecurity & Account Recovery Team"
            sla_timeline = "Immediate temporary suspension <= 15 mins"
            reasons.append("Potential account compromise during access request")
            actions = [
                "Temporarily suspend net/mobile banking access immediately",
                "Verify customer via branch/video KYC before issuing fresh IPIN",
            ]
        elif any(k in lower for k in ["locked", "salary", "not credited", "failed"]):
            risk_level = "Low"
            risk_score = 0.30
            target_team = "Digital Banking & Operations Support"
            sla_timeline = "IPIN reset immediate | NEFT/RTGS trace within 1 working day"
            reasons.append("Standard login reset or salary/NEFT trace request")
            actions = [
                "Guide customer through IPIN reset via ATM, IVR, or branch",
                "Advise HR payroll batch check and raise NEFT/RTGS trace if past EOD",
            ]
        else:
            risk_level = "Low"
            risk_score = 0.20
            target_team = "Frontline Customer Support"
            sla_timeline = "Account service request processed within 1-2 working days"
            reasons.append("Routine account service or joint account inquiry")
            actions = [
                "Share operational mode options and branch documentation checklist",
            ]

    # Blend urgency score gently without overriding domain severity
    blended_score = round(min(1.0, 0.75 * risk_score + 0.25 * urgency_score), 3)

    return {
        "risk_level": risk_level,
        "risk_score": blended_score,
        "escalate": escalate,
        "target_team": target_team,
        "sla_timeline": sla_timeline,
        "detected_amount_inr": amount,
        "risk_reasons": reasons,
        "suggested_actions": actions,
    }
