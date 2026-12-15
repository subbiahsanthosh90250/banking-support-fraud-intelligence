"""Utility functions for text normalization, entity extraction, and logging."""

import logging
import re
from typing import Optional


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger instance with standard formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def extract_inr_amount(text: str) -> Optional[float]:
    """Extract the largest INR currency amount mentioned in a customer query."""
    if not text:
        return None
    patterns = [
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)",
        r"([\d,]+(?:\.\d+)?)\s*(?:rupees|inr)",
    ]
    amounts = []
    lower_text = text.lower()
    for pattern in patterns:
        for match in re.findall(pattern, lower_text, flags=re.IGNORECASE):
            cleaned = match.replace(",", "").strip()
            try:
                amounts.append(float(cleaned))
            except ValueError:
                continue

    # Check lakh notation such as "2 lakh" or "5L"
    lakh_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|l\b)", lower_text, flags=re.IGNORECASE
    )
    for match in lakh_matches:
        try:
            amounts.append(float(match) * 100000.0)
        except ValueError:
            continue

    return max(amounts) if amounts else None


def clean_query_text(text: str) -> str:
    """Normalize whitespace and strip unsafe control characters from input text."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()
