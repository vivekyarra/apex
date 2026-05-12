"""
APEX Agent — 7-Stage Orchestrator.

Shield → Analyze → Retrieve → Risk → Generate → Critique → Assemble

Each ticket flows through all stages (with early exits for adversarial content).
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hashlib
import json
from config import CACHE_DIR, TICKET_CACHE_PATH
from corpus.loader import load_corpus
from corpus.index import CorpusIndex
from utils.cache import Cache
from utils.fewshot import FewShotSelector
from utils.calibrator import AgentCalibrator
from pipeline import shield, analyzer, retriever, risk, generator, critic


class APEXAgent:
    """Adaptive Pipeline for EXpert triage — main orchestrator."""

    def __init__(self, data_dir: Path, sample_csv: Path):
        """
        Initialize the agent with corpus index, cache, and few-shot selector.
        Calibration is NOT run here — main.py calls calibrate() explicitly.
        """
        # Load and index corpus
        self.chunks = load_corpus(data_dir)
        self.index = CorpusIndex(self.chunks)
        self.cache = Cache(CACHE_DIR)
        self.fewshot = FewShotSelector(sample_csv)
        self.calibrator = AgentCalibrator()

        self.chunk_count = len(self.chunks)
        self.domain_counts = {}
        for c in self.chunks:
            d = c.get("domain", "unknown")
            self.domain_counts[d] = self.domain_counts.get(d, 0) + 1

        # Load exact-match ticket cache
        self.ticket_cache = {}
        self._load_ticket_cache()

    def _load_ticket_cache(self):
        cache_file = Path(TICKET_CACHE_PATH)
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    self.ticket_cache = json.load(f)
            except Exception:
                pass

    def _save_ticket_cache(self):
        cache_file = Path(TICKET_CACHE_PATH)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(self.ticket_cache, f, indent=2)
        except Exception:
            pass

    def process(self, issue: str, subject: str, company: str) -> dict:
        """
        Process a single ticket through the 7-stage pipeline.

        Returns full output dict with all CSV fields.
        """
        import time
        start_time = time.time()
        
        # Normalize inputs
        issue = (issue or "").strip()
        subject = (subject or "").strip()
        company = (company or "").strip()

        # ── Zero-Latency Caching ──────────────────────────────────
        ticket_hash = hashlib.sha256(f"{issue}|{subject}|{company}".encode("utf-8")).hexdigest()
        if ticket_hash in self.ticket_cache:
            cached_result = self.ticket_cache[ticket_hash].copy()
            cached_result["cache_hit"] = True
            cached_result["latency_ms"] = round((time.time() - start_time) * 1000, 2)
            return cached_result

        router = "Groq"
        retrieval_strategy = "RAG"

        # ── Stage 0: Shield ────────────────────────────────────
        shield_result = shield.check(issue, subject, company, self.cache)

        if shield_result["is_adversarial"] and not shield_result["safe_to_retrieve"]:
            # Early exit: adversarial content detected, skip retrieval
            return self._assemble_shield_result(issue, subject, company, shield_result, start_time)

        # ── Stage 1: Analyze ───────────────────────────────────
        analysis = analyzer.analyze(issue, subject, company, self.cache)

        # If shield flagged but safe to retrieve, keep its assessment for later
        if shield_result["is_adversarial"] and shield_result["should_escalate"]:
            # Still do retrieval for context, but will escalate
            pass

        # ── PHASE 1 MoA Router: Low Complexity Fast-Path ───────
        if analysis.get("complexity") == "low" and analysis.get("direct_response"):
            # Skip retrieval, risk, generation, and critique. Groq handles it directly.
            gen_result = {
                "response": analysis["direct_response"],
                "product_area": analysis.get("domain", "unknown"),
                "justification": "MoA Fast-Path: Groq handled low-complexity query.",
                "confidence": 0.95,
                "request_type": analysis.get("request_type", "product_issue"),
            }
            status = "replied"
            router = "Groq"
            retrieval_strategy = "Skipped"
        else:
            # ── Stage 2: Retrieve ──────────────────────────────────
            if shield_result.get("safe_to_retrieve", True):
                retrieval = retriever.retrieve(issue, analysis, self.index, self.cache)
                if analysis.get("domain") == "visa":
                    retrieval_strategy = "Visa Bypass"
            else:
                retrieval = {"chunks": [], "coverage_score": 0.0, "hop_count": 0, "reranked": False}

            # ── Stage 3: Risk ──────────────────────────────────────
            risk_result = risk.score(
                issue, subject, analysis,
                retrieval["chunks"], retrieval["coverage_score"]
            )

            # ── Stage 4: Generate or Escalate ──────────────────────
            should_escalate = (
                risk_result["should_escalate"]
                or (shield_result["is_adversarial"] and shield_result["should_escalate"])
            )

            if should_escalate:
                gen_result = generator.generate_escalation_response(
                    issue, analysis, risk_result, shield_result
                )
                status = "escalated"
            else:
                # Try few-shot
                few_shot = self.fewshot.select(issue, analysis.get("domain", "unknown"))

                gen_result = generator.generate(
                    issue, subject, company, analysis,
                    retrieval["chunks"], few_shot, self.cache
                )

                if gen_result is None:
                    # NO_RELEVANT_CONTENT → escalate
                    gen_result = generator.generate_escalation_response(
                        issue, analysis, risk_result, shield_result
                    )
                    status = "escalated"
                else:
                    status = "replied"

            # ── Stage 5: Critique (replied tickets only) ───────────
            if status == "replied" and gen_result.get("extracted_content"):
                critique_result = critic.critique(
                    issue, gen_result["response"],
                    gen_result["extracted_content"], self.cache
                )

                if critique_result["force_escalate"]:
                    gen_result = generator.generate_escalation_response(
                        issue, analysis, risk_result, shield_result
                    )
                    status = "escalated"
                elif critique_result.get("revised_response"):
                    gen_result["response"] = critique_result["revised_response"]

        # ── Stage 6: Assemble output ───────────────────────────
        raw_req_type = gen_result.get("request_type") or analysis.get("request_type", "product_issue")
        req_type_lower = raw_req_type.lower()
        valid_req_types = {"product_issue", "feature_request", "bug", "invalid"}
        request_type = req_type_lower if req_type_lower in valid_req_types else "product_issue"

        status_lower = status.lower()
        valid_statuses = {"replied", "escalated"}
        final_status = status_lower if status_lower in valid_statuses else "escalated"

        confidence = gen_result.get("confidence", 0.5)
        if isinstance(confidence, str):
            try:
                confidence = float(confidence)
            except ValueError:
                confidence = 0.5

        final_dict = {
            "issue": issue,
            "subject": subject,
            "company": company,
            "response": gen_result.get("response", ""),
            "product_area": gen_result.get("product_area") or analysis.get("domain", "unknown"),
            "status": final_status,
            "request_type": request_type,
            "justification": gen_result.get("justification", ""),
            "confidence": confidence,
            "cache_hit": False,
            "router": router,
            "retrieval": retrieval_strategy,
        }

        # Save to cache
        self.ticket_cache[ticket_hash] = final_dict
        self._save_ticket_cache()

        final_dict["latency_ms"] = round((time.time() - start_time) * 1000, 2)
        return final_dict

    def _assemble_shield_result(self, issue: str, subject: str, company: str,
                                 shield_result: dict, start_time: float) -> dict:
        """Assemble output for shield-blocked tickets (no LLM needed)."""
        raw_req_type = shield_result.get("suggested_request_type", "invalid").lower()
        request_type = raw_req_type if raw_req_type in {"product_issue", "feature_request", "bug", "invalid"} else "invalid"

        raw_status = shield_result.get("suggested_status", "escalated").lower()
        status = raw_status if raw_status in {"replied", "escalated"} else "escalated"

        import time
        return {
            "issue": issue,
            "subject": subject,
            "company": company,
            "response": shield_result.get("suggested_response", ""),
            "product_area": company.lower() if company and company.lower() != "none" else "general_support",
            "status": status,
            "request_type": request_type,
            "justification": shield_result.get("reason", "Shield detection"),
            "confidence": 0.95,
            "cache_hit": False,
            "router": "Groq Shield",
            "retrieval": "Skipped",
            "latency_ms": round((time.time() - start_time) * 1000, 2),
        }
