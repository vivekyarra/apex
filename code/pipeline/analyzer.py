"""
APEX Pipeline Stage 1 — Ticket Analysis + Query Expansion.

Single LLM call to classify domain, request_type, urgency,
generate expanded search queries, and extract entities.
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GROQ_MODEL, MAX_TOKENS_FAST
from utils.llm import call_groq, parse_json_response
from utils.cache import Cache


ANALYSIS_SYSTEM_PROMPT = """You are an elite triage router for HackerRank, Claude, and Visa support.

Analyze the ticket and output valid JSON exactly matching this schema:

{
  "domain": "hackerrank" | "claude" | "visa" | "unknown",
  "request_type": "product_issue" | "feature_request" | "bug" | "invalid",
  "primary_intent": "<one sentence: what does the user actually need?>",
  "urgency": "critical" | "high" | "normal" | "low",
  "complexity": "low" | "high",
  "direct_response": "<if complexity is low, write the final response to the user here. Otherwise null>",
  "is_multi_intent": <true/false>,
  "detected_entities": [<list>],
  "expanded_queries": ["<q1>", "<q2>", "<q3>"]
}

Rules:
- complexity = "low" ONLY for simple pleasantries (e.g. "thanks"), clear off-topic queries ("who is iron man?"), or very simple requests needing no corpus lookup. Otherwise "high".
- If complexity is "low", you MUST provide a professional `direct_response` handling the issue.
- domain: infer from content if missing.
- urgency: "critical" for outages/fraud/security.
- Output ONLY the JSON object."""


def analyze(issue: str, subject: str, company: str, cache: Cache) -> dict:
    """
    Analyze a support ticket using a single LLM call.

    Returns dict with: domain, request_type, primary_intent, urgency,
    is_multi_intent, detected_entities, expanded_queries
    """
    # Build user prompt
    prompt = f"Issue: {issue}\nSubject: {subject}\nCompany: {company}"

    response_text = call_groq(
        prompt=prompt,
        system=ANALYSIS_SYSTEM_PROMPT,
        model=GROQ_MODEL,
        cache=cache,
        max_tokens=MAX_TOKENS_FAST,
        json_mode=True,
    )

    result = parse_json_response(response_text)

    # Apply defaults for missing/fallback fields
    defaults = {
        "domain": _infer_domain_fallback(issue, subject, company),
        "request_type": "product_issue",
        "primary_intent": issue[:100],
        "urgency": "normal",
        "complexity": "high",
        "direct_response": None,
        "is_multi_intent": False,
        "detected_entities": [],
        "expanded_queries": _generate_fallback_queries(issue, subject),
    }

    for key, default_val in defaults.items():
        if key not in result or result.get("_fallback"):
            result[key] = default_val

    # Validate domain
    if result["domain"] not in ("hackerrank", "claude", "visa", "unknown"):
        result["domain"] = _infer_domain_fallback(issue, subject, company)

    # Validate request_type
    if result["request_type"] not in ("product_issue", "feature_request", "bug", "invalid"):
        result["request_type"] = "product_issue"

    # Ensure expanded_queries is a list of 3
    if not isinstance(result.get("expanded_queries"), list) or len(result["expanded_queries"]) < 1:
        result["expanded_queries"] = _generate_fallback_queries(issue, subject)

    return result


def _infer_domain_fallback(issue: str, subject: str, company: str) -> str:
    """Rule-based domain inference as fallback."""
    text = f"{issue} {subject} {company}".lower()

    if company and company.lower() not in ("none", ""):
        company_lower = company.lower()
        if "hackerrank" in company_lower:
            return "hackerrank"
        if "claude" in company_lower:
            return "claude"
        if "visa" in company_lower:
            return "visa"

    # Content-based inference
    hr_keywords = ["hackerrank", "assessment", "test", "coding", "candidate",
                   "hiring", "interview", "proctoring", "challenge", "submission",
                   "certificate", "score", "recruiter"]
    claude_keywords = ["claude", "anthropic", "ai model", "conversation",
                       "workspace", "bedrock", "prompt", "api key"]
    visa_keywords = ["visa", "card", "payment", "transaction", "merchant",
                     "cheque", "fraud", "stolen card", "chargeback"]

    hr_count = sum(1 for kw in hr_keywords if kw in text)
    claude_count = sum(1 for kw in claude_keywords if kw in text)
    visa_count = sum(1 for kw in visa_keywords if kw in text)

    max_count = max(hr_count, claude_count, visa_count)
    if max_count == 0:
        return "unknown"
    if hr_count == max_count:
        return "hackerrank"
    if claude_count == max_count:
        return "claude"
    return "visa"


def _generate_fallback_queries(issue: str, subject: str) -> list[str]:
    """Generate basic expanded queries without LLM."""
    base = f"{issue} {subject}".strip()
    words = base.split()[:10]
    q1 = " ".join(words)
    q2 = f"how to {q1}" if not q1.lower().startswith("how") else q1
    q3 = f"support help {q1}"
    return [q1, q2, q3]
