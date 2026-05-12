"""
APEX Pipeline Stage 5 — Constitutional Self-Critique.

Checks generated response against 6 constitutional principles.
Can force escalation for critical violations or trigger one revision pass.
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_FAST, MODEL_QUALITY, MAX_TOKENS_FAST, MAX_TOKENS_RESPONSE, CONSTITUTIONAL_PRINCIPLES
from utils.llm import call_llm, parse_json_response
from utils.cache import Cache


def critique(issue: str, response: str, extracted_content: str,
             cache: Cache) -> dict:
    """
    Constitutional self-critique of a generated response.

    Returns: {
        passed: bool,
        violations: list[str],
        revised_response: str | None,
        force_escalate: bool,
    }
    """
    # Build principles list
    principles_text = "\n".join(
        f"{i+1}. {p}" for i, p in enumerate(CONSTITUTIONAL_PRINCIPLES)
    )

    critique_prompt = (
        f"Support ticket issue: {issue}\n\n"
        f"Generated response: {response}\n\n"
        f"Corpus content used: {extracted_content[:1500]}\n\n"
        f"Check the response against these principles and identify any violations."
    )

    critique_system = (
        f"You are a quality auditor for support responses.\n"
        f"Check the response against these principles:\n{principles_text}\n\n"
        f"For each violated principle, quote the specific claim that violates it.\n"
        f'Output ONLY valid JSON: {{"passed": bool, "violations": '
        f'[{{"principle": <number>, "claim": "<quoted text>", "reason": "<why>"}}], '
        f'"severity": "none" | "minor" | "major" | "critical"}}'
    )

    response_text = call_llm(
        prompt=critique_prompt,
        system=critique_system,
        model=MODEL_FAST,
        cache=cache,
        max_tokens=MAX_TOKENS_FAST,
        json_mode=True,
    )

    result = parse_json_response(response_text)

    # Handle fallback / parse errors
    if result.get("_fallback"):
        return {
            "passed": True,
            "violations": [],
            "revised_response": None,
            "force_escalate": False,
        }

    severity = result.get("severity", "none")
    violations = result.get("violations", [])
    violation_strs = [
        f"Principle {v.get('principle', '?')}: {v.get('reason', 'unknown')}"
        for v in violations
        if isinstance(v, dict)
    ]

    # Critical: force escalate (hallucination of critical info)
    if severity == "critical":
        return {
            "passed": False,
            "violations": violation_strs,
            "revised_response": None,
            "force_escalate": True,
        }

    # Major: trigger ONE revision pass
    if severity == "major" and violation_strs:
        revised = _revise_response(issue, response, violations, extracted_content, cache)
        return {
            "passed": False,
            "violations": violation_strs,
            "revised_response": revised,
            "force_escalate": False,
        }

    # Minor or none: pass
    return {
        "passed": True,
        "violations": violation_strs,
        "revised_response": None,
        "force_escalate": False,
    }


def _revise_response(issue: str, original_response: str,
                     violations: list[dict], extracted_content: str,
                     cache: Cache) -> str | None:
    """Single revision pass to fix major violations."""
    violations_text = "\n".join(
        f"- {v.get('reason', 'unknown violation')}"
        for v in violations if isinstance(v, dict)
    )

    revision_prompt = (
        f"Original response: {original_response}\n\n"
        f"Violations to fix:\n{violations_text}\n\n"
        f"Corpus content to use:\n{extracted_content[:2000]}\n\n"
        f"Revise the response to fix these violations. Use only the corpus content above."
    )

    response_text = call_llm(
        prompt=revision_prompt,
        system=(
            "Revise this support response to fix the identified violations. "
            "Use ONLY the provided corpus content. "
            'Output ONLY valid JSON: {"response": "..."}'
        ),
        model=MODEL_QUALITY,
        cache=cache,
        max_tokens=MAX_TOKENS_RESPONSE,
        json_mode=True,
    )

    result = parse_json_response(response_text)
    return result.get("response")
