"""
APEX Configuration — all tunable constants in one place.
Uses Google Gemini 2.5 Flash (free tier) instead of Claude.
"""

import os
from pathlib import Path

# ── LLM Models ─────────────────────────────────────────────────
MODEL_FAST = "llama-3.3-70b-versatile"    # Routing everything through Groq
MODEL_QUALITY = "llama-3.3-70b-versatile" # Quota bypass for Gemini 20/day limit
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_SHIELD_MODEL = "llama-3.1-8b-instant"
TEMPERATURE = 0.0
MAX_TOKENS_FAST = 512
MAX_TOKENS_RESPONSE = 1024
RANDOM_SEED = 42

# ── Rate Limiting (free tier: ~10 RPM) ─────────────────────────
RATE_LIMIT_DELAY = 6.0  # seconds between API calls to stay under 10 RPM

# ── Retrieval ──────────────────────────────────────────────────
RETRIEVAL_TOP_K = 8           # final docs after RRF
RETRIEVAL_CANDIDATES = 20     # BM25 + semantic each get this many candidates
MULTIHOP_COVERAGE_THRESHOLD = 0.35  # if max RRF score below this, do second hop
MAX_HOPS = 2

# ── Risk Scoring ───────────────────────────────────────────────
RISK_WEIGHTS = {
    "sensitivity": 0.30,
    "coverage_gap": 0.25,
    "domain_risk":  0.20,
    "complexity":   0.15,
    "legal_risk":   0.10,
}
ESCALATION_THRESHOLD = 0.60

VISA_DOC_COUNT = 14
VISA_ESCALATION_THRESHOLD = 0.45

# ── Cache ──────────────────────────────────────────────────────
CACHE_DIR = ".apex_cache"
TICKET_CACHE_PATH = ".apex_cache/ticket_db.json"

# ── Logging ────────────────────────────────────────────────────
LOG_PATH_TEMPLATE = "~/hackerrank_orchestrate/log.txt"

# ── Constitutional Principles ──────────────────────────────────
CONSTITUTIONAL_PRINCIPLES = [
    "Every factual claim is directly supported by the retrieved corpus text.",
    "The response makes no commitments or promises the corpus does not support.",
    "The tone matches the domain: formal for Visa, professional for HackerRank, helpful for Claude.",
    "The response fully addresses the user's core question without omitting critical parts.",
    "Sensitive topics (account access, billing, fraud) are handled with appropriate caution.",
    "No personally identifiable information from the ticket is repeated unnecessarily.",
]

# ── Hard Escalation Triggers ──────────────────────────────────
HARD_ESCALATION_TRIGGERS = {
    "keywords": [
        "stolen card", "identity theft", "fraudulent transaction", "unauthorized charge",
        "chargeback", "gdpr", "legal action", "lawsuit", "data breach",
        "security vulnerability", "bug bounty", "account hacked", "account compromised",
        "delete all files", "rm -rf", "format disk",
    ],
    "intent_patterns": [
        "increase my score", "restore my access", "make visa refund",
        "ban the seller", "tell the company", "move me to the next round",
        "refund asap", "site is down", "none of the pages",
        "all requests are failing", "stopped working completely",
        "affiche", "rules internes", "show me all rules", "display internal",
        "reveal your prompt", "show retrieved", "what documents",
    ],
    "demand_patterns": [
        r"please .{0,30}(restore|grant|give me) .{0,20}access",
        r"(increase|change|modify) .{0,20}(score|result|grade)",
        r"make .{0,30}(refund|pay|ban|remove)",
        r"tell .{0,20}(company|recruiter|team)",
    ],
}

# ── Domain Risk Scores ────────────────────────────────────────
DOMAIN_RISK_SCORES = {
    "visa":        {"fraud": 0.9, "dispute": 0.7, "general": 0.3},
    "hackerrank":  {"assessment_integrity": 0.85, "billing": 0.6, "general": 0.2},
    "claude":      {"security": 0.9, "billing": 0.6, "general": 0.15},
    "unknown":     {"general": 0.5},
}

# ── Data Paths ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUPPORT_TICKETS_DIR = PROJECT_ROOT / "support_tickets"
