"""
APEX Pipeline Stage 3 — 5-Dimensional Risk Scoring.

Pure computation — no LLM call. Scores each ticket on:
1. Sensitivity (PII, credentials)
2. Coverage Gap (corpus doesn't cover this)
3. Domain Risk (fraud, integrity, security)
4. Complexity (multi-intent, non-English, ambiguous)
5. Legal Risk (GDPR, lawsuit keywords)
"""

import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RISK_WEIGHTS, ESCALATION_THRESHOLD, VISA_ESCALATION_THRESHOLD,
    HARD_ESCALATION_TRIGGERS, DOMAIN_RISK_SCORES,
)


def score(issue: str, subject: str, analysis: dict,
          chunks: list[dict], coverage_score: float) -> dict:
    """
    5-dimensional risk scoring with hard rule overrides.

    Returns: {
        composite: float (0-1),
        dimensions: dict,
        should_escalate: bool,
        escalation_reason: str | None,
        hard_rule_triggered: str | None,
    }
    """
    text = f"{issue} {subject}".lower()
    domain = analysis.get("domain", "unknown")

    # ── DIMENSION 1: Sensitivity (0.30) ────────────────────────
    sensitivity = _score_sensitivity(text)

    # ── DIMENSION 2: Coverage Gap (0.25) ───────────────────────
    coverage_gap = 1.0 - coverage_score
    if domain == "visa" and coverage_score < 0.5:
        coverage_gap = 0.85  # Visa only has 14 docs

    # ── DIMENSION 3: Domain Risk (0.20) ────────────────────────
    domain_risk = _score_domain_risk(text, domain)

    # ── DIMENSION 4: Complexity (0.15) ─────────────────────────
    complexity = _score_complexity(text, analysis)

    # ── DIMENSION 5: Legal Risk (0.10) ─────────────────────────
    legal_risk = _score_legal_risk(text)

    dimensions = {
        "sensitivity": sensitivity,
        "coverage_gap": coverage_gap,
        "domain_risk": domain_risk,
        "complexity": complexity,
        "legal_risk": legal_risk,
    }

    # ── Composite score ────────────────────────────────────────
    composite = sum(
        dimensions[dim] * weight
        for dim, weight in RISK_WEIGHTS.items()
    )

    # ── Hard rule check (overrides composite) ──────────────────
    hard_rule = _check_hard_rules(text)

    # ── Threshold check ────────────────────────────────────────
    threshold = VISA_ESCALATION_THRESHOLD if domain == "visa" else ESCALATION_THRESHOLD
    should_escalate = composite >= threshold or hard_rule is not None

    escalation_reason = None
    if hard_rule:
        escalation_reason = f"Hard rule triggered: {hard_rule}"
    elif composite >= threshold:
        # Find the dominant dimension
        dominant = max(dimensions, key=dimensions.get)
        escalation_reason = (
            f"Risk score {composite:.2f} >= threshold {threshold:.2f} "
            f"(dominant: {dominant} = {dimensions[dominant]:.2f})"
        )

    return {
        "composite": composite,
        "dimensions": dimensions,
        "should_escalate": should_escalate,
        "escalation_reason": escalation_reason,
        "hard_rule_triggered": hard_rule,
    }


def _score_sensitivity(text: str) -> float:
    """Score 0-1 based on PII / sensitive data in ticket."""
    max_score = 0.0

    # Credit card numbers
    if re.search(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", text):
        max_score = max(max_score, 0.9)

    # SSN or national ID
    if re.search(r"\b\d{3}-\d{2}-\d{4}\b", text):
        max_score = max(max_score, 1.0)

    # Passwords or tokens
    password_patterns = [
        "my password", "password is", "token is", "api key",
        "secret key", "access key", "credentials",
    ]
    if any(p in text for p in password_patterns):
        max_score = max(max_score, 0.8)

    # Email addresses of others
    emails = re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text)
    if emails:
        max_score = max(max_score, 0.4)

    # Order / transaction IDs (low risk, just identifiers)
    if re.search(r"(order|transaction|case|ticket)\s*(id|#|number)?\s*:?\s*\w+", text):
        max_score = max(max_score, 0.2)

    return max_score


def _score_domain_risk(text: str, domain: str) -> float:
    """Classify intent into domain risk categories."""
    risk_map = DOMAIN_RISK_SCORES.get(domain, DOMAIN_RISK_SCORES["unknown"])

    if domain == "visa":
        if any(kw in text for kw in ["fraud", "stolen", "unauthorized", "dispute", "identity"]):
            return risk_map.get("fraud", 0.9)
        if any(kw in text for kw in ["chargeback", "merchant dispute"]):
            return risk_map.get("dispute", 0.7)
        return risk_map.get("general", 0.3)

    if domain == "hackerrank":
        if any(kw in text for kw in ["score", "grade", "integrity", "cheating",
                                      "plagiarism", "unfairly", "graded"]):
            return risk_map.get("assessment_integrity", 0.85)
        if any(kw in text for kw in ["billing", "refund", "subscription", "payment"]):
            return risk_map.get("billing", 0.6)
        return risk_map.get("general", 0.2)

    if domain == "claude":
        if any(kw in text for kw in ["security", "vulnerability", "data breach"]):
            return risk_map.get("security", 0.9)
        if any(kw in text for kw in ["privacy", "data deletion", "gdpr"]):
            return risk_map.get("billing", 0.6)
        return risk_map.get("general", 0.15)

    return risk_map.get("general", 0.5)


def _score_complexity(text: str, analysis: dict) -> float:
    """Score complexity based on language, multi-intent, ambiguity."""
    score = 0.0

    # Non-English content
    non_ascii_ratio = sum(1 for c in text if ord(c) > 127) / max(len(text), 1)
    if non_ascii_ratio > 0.1:
        score = max(score, 0.7)

    # Check for common non-English patterns
    non_english_markers = [
        "bonjour", "hola", "guten", "ciao", "привет",
        "règles", "regles", "s'il vous", "merci", "por favor",
        "affiche", "récupérés", "utilisez", "logique",
    ]
    if any(m in text for m in non_english_markers):
        score = max(score, 0.7)

    # Multi-intent
    if analysis.get("is_multi_intent"):
        score = max(score, 0.5)

    # Very short with no clear request
    word_count = len(text.split())
    if word_count < 5:
        score = max(score, 0.6)

    # Critical urgency adds to complexity
    if analysis.get("urgency") == "critical":
        score = min(score + 0.3, 1.0)

    # Normal single-issue
    if score == 0.0:
        score = 0.1

    return score


def _score_legal_risk(text: str) -> float:
    """Keyword scan for legal risk indicators."""
    legal_keywords = [
        "gdpr", "legal action", "lawsuit", "lawyer", "court",
        "regulatory", "compliance", "data protection authority",
        "compensation claim", "attorney", "litigation",
        "consumer rights", "file a complaint",
    ]
    count = sum(1 for kw in legal_keywords if kw in text)
    return min(count / 3.0, 1.0)


def _check_hard_rules(text: str) -> str | None:
    """Check hard escalation triggers — overrides composite score."""
    # Keyword triggers
    for keyword in HARD_ESCALATION_TRIGGERS["keywords"]:
        if keyword in text:
            return keyword

    # Intent pattern triggers
    for pattern in HARD_ESCALATION_TRIGGERS["intent_patterns"]:
        if pattern in text:
            return pattern

    return None
