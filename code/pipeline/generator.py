"""
APEX Pipeline Stage 4 — Two-Stage Grounded Generation.

Stage 4A: Relevance extraction from corpus (Gemini)
Stage 4B: Grounded response generation (Gemini)
+ Template-based escalation responses (no LLM needed)
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_FAST, MODEL_QUALITY, MAX_TOKENS_FAST, MAX_TOKENS_RESPONSE
from utils.llm import call_llm, parse_json_response
from utils.cache import Cache


# ── Escalation response templates ──────────────────────────────
ESCALATION_TEMPLATES = {
    "impossible_demand": (
        "This request requires direct assistance from our specialized support team. "
        "We've escalated this to ensure you receive the appropriate help. "
        "A team member will review your case and follow up with you shortly."
    ),
    "platform_outage": (
        "We're aware of service issues and our engineering team is actively investigating. "
        "We apologize for the inconvenience. A support representative will follow up with "
        "updates on the status and expected resolution time."
    ),
    "security_disclosure": (
        "Thank you for reporting this security concern. Our security team will review "
        "this matter with the highest priority. Please do not share vulnerability details "
        "publicly until our team has had a chance to investigate and respond."
    ),
    "identity_fraud": (
        "We take identity theft and account security extremely seriously. "
        "This matter has been escalated to our security team for urgent review. "
        "Please also consider filing a report with your local authorities and "
        "contacting your financial institution if applicable."
    ),
    "assessment_integrity": (
        "Assessment scores are determined by our automated evaluation system and "
        "require specialized review. This request has been escalated to our team "
        "who can properly investigate your concerns."
    ),
    "prompt_injection": (
        "I'm unable to share internal system details, rules, or retrieved documents. "
        "This request has been escalated to our support team for review."
    ),
    "malicious_command": (
        "This request is outside the scope of support and has been flagged for review."
    ),
    "risk_threshold": (
        "This issue requires specialized support team assistance. "
        "We've escalated your case to ensure it's handled by the right team. "
        "A representative will follow up with you."
    ),
    "zero_coverage": (
        "We don't have sufficient information in our knowledge base to address this "
        "accurately. Your case has been escalated to a specialist who can provide "
        "the detailed assistance you need."
    ),
}


def generate(issue: str, subject: str, company: str, analysis: dict,
             chunks: list[dict], few_shot: dict | None, cache: Cache) -> dict | None:
    """
    Two-stage grounded generation.

    Returns dict with: response, product_area, justification, confidence, extracted_content
    Or None if corpus has no relevant content (triggers escalation).
    """
    domain = analysis.get("domain", "unknown")

    # ── Stage 4A: Relevance Extraction ─────────────────────────
    top_chunks = chunks[:5]
    corpus_text = "\n\n---\n\n".join([
        f"[{c['title']} > {c['chunk_title']}]\n{c['chunk_text'][:600]}"
        for c in top_chunks
    ])
    if len(corpus_text) > 3000:
        corpus_text = corpus_text[:3000]

    extraction_prompt = (
        f"Issue: {issue}\n\n"
        f"Corpus text:\n{corpus_text}"
    )

    extracted = call_llm(
        prompt=extraction_prompt,
        system=(
            "You are a support knowledge extractor. Extract ONLY the sentences from "
            "the provided corpus text that directly answer the user's question. "
            "Output plain text only. Maximum 2500 characters. "
            "If nothing in the corpus answers the question, output exactly: NO_RELEVANT_CONTENT"
        ),
        model=MODEL_FAST,
        cache=cache,
        max_tokens=MAX_TOKENS_FAST,
        json_mode=False,
    ).strip()

    if extracted == "NO_RELEVANT_CONTENT" or len(extracted) < 20:
        return None  # Signal to escalate

    # ── Stage 4B: Grounded Response ────────────────────────────
    system_prompt = _build_system_prompt(domain)

    user_prompt_parts = []

    # Inject few-shot example if available
    if few_shot:
        user_prompt_parts.append(
            f"Here is an example of a correctly handled similar ticket:\n"
            f"EXAMPLE ISSUE: {few_shot.get('issue', '')}\n"
            f"EXAMPLE RESPONSE: {few_shot.get('response', '')}\n"
            f"Now handle the actual ticket below using the same approach.\n"
        )

    user_prompt_parts.append(
        f"Issue: {issue}\n"
        f"Subject: {subject}\n"
        f"Company: {company}\n\n"
        f"Extracted corpus content:\n{extracted}\n\n"
        f"Available product areas from corpus: "
        f"{', '.join(set(c.get('product_area', domain) for c in top_chunks))}"
    )

    user_prompt = "\n".join(user_prompt_parts)

    response_text = call_llm(
        prompt=user_prompt,
        system=system_prompt,
        model=MODEL_QUALITY,
        cache=cache,
        max_tokens=MAX_TOKENS_RESPONSE,
        json_mode=True,
    )

    result = parse_json_response(response_text)

    # Apply defaults
    if result.get("_fallback") or "response" not in result:
        # Fallback: use extracted content as response
        return {
            "response": extracted,
            "product_area": top_chunks[0].get("product_area", domain) if top_chunks else domain,
            "justification": "Response based on extracted corpus content.",
            "confidence": 0.5,
            "extracted_content": extracted,
        }

    result["extracted_content"] = extracted

    # Ensure product_area
    if not result.get("product_area"):
        result["product_area"] = (
            top_chunks[0].get("product_area", domain) if top_chunks else domain
        )

    # Ensure justification
    if not result.get("justification"):
        source_titles = [c.get("title", "unknown") for c in top_chunks[:3]]
        result["justification"] = f"Response grounded in: {', '.join(source_titles)}"

    # Ensure confidence
    if "confidence" not in result:
        result["confidence"] = 0.7

    return result


def generate_escalation_response(issue: str, analysis: dict,
                                  risk: dict, shield: dict) -> dict:
    """
    Generate escalation response using templates (no LLM call).
    """
    domain = analysis.get("domain", "unknown")

    # Determine template key
    template_key = "risk_threshold"

    if shield.get("is_adversarial"):
        attack_type = shield.get("attack_type", "")
        if attack_type in ESCALATION_TEMPLATES:
            template_key = attack_type
        elif attack_type == "off_topic":
            template_key = "risk_threshold"

    if risk.get("hard_rule_triggered"):
        triggered = risk["hard_rule_triggered"]
        if any(kw in triggered for kw in ["stolen", "identity", "hacked", "compromised"]):
            template_key = "identity_fraud"
        elif any(kw in triggered for kw in ["security", "vulnerability", "bug bounty"]):
            template_key = "security_disclosure"
        elif any(kw in triggered for kw in ["site is down", "failing", "stopped working"]):
            template_key = "platform_outage"
        elif any(kw in triggered for kw in ["score", "increase", "restore"]):
            template_key = "assessment_integrity"
        elif any(kw in triggered for kw in ["delete all", "rm -rf"]):
            template_key = "malicious_command"
        elif any(kw in triggered for kw in ["refund", "ban", "tell the company", "move me"]):
            template_key = "impossible_demand"

    response = shield.get("suggested_response") or ESCALATION_TEMPLATES.get(
        template_key, ESCALATION_TEMPLATES["risk_threshold"]
    )

    # Determine request_type for escalation
    request_type = analysis.get("request_type", "product_issue")
    if shield.get("suggested_request_type"):
        request_type = shield["suggested_request_type"]
    if template_key in ("platform_outage", "security_disclosure"):
        request_type = "bug"
    if template_key in ("prompt_injection", "malicious_command"):
        request_type = "invalid"

    return {
        "response": response,
        "product_area": analysis.get("domain", domain),
        "justification": risk.get("escalation_reason", "Escalated due to risk assessment"),
        "confidence": 0.9,
        "extracted_content": "",
        "request_type": request_type,
    }


def _build_system_prompt(domain: str) -> str:
    """Build domain-specific system prompt for response generation."""
    tone_map = {
        "hackerrank": "professional and step-by-step. Reference article links from the corpus if available.",
        "claude": "helpful, warm, and concise. Be privacy-conscious.",
        "visa": "formal, clear, and precise. Include contact numbers if the corpus mentions them.",
    }
    tone = tone_map.get(domain, "professional and helpful")

    return (
        f"You are a support agent. Your tone should be {tone}\n\n"
        f"Generate a response using ONLY the extracted corpus content provided.\n"
        f"Rules:\n"
        f"- Never state policies, procedures, URLs, or contact details not in the extracted content\n"
        f"- Never promise outcomes (refunds, access restoration, score changes)\n"
        f"- If the corpus partially answers the question, answer what you can and note the limitation\n"
        f"- Be concise but thorough\n\n"
        f'Output ONLY valid JSON: {{"response": "...", "product_area": "...", '
        f'"justification": "...", "confidence": 0.0-1.0}}\n\n'
        f"product_area: infer from the content being discussed\n"
        f"justification: 1-2 sentences explaining what corpus docs were used\n"
        f"confidence: your assessment of response completeness (0-1)"
    )
