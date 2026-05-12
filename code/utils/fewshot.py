"""
APEX Dynamic Few-Shot Selector.

Loads sample tickets and uses BM25 to find the most similar
example for few-shot injection into the generator prompt.
"""

import csv
from pathlib import Path
from rank_bm25 import BM25Okapi


class FewShotSelector:
    """Select the best few-shot example from sample tickets using BM25."""

    def __init__(self, sample_csv: Path):
        self.examples = []
        self.bm25 = None

        try:
            with open(sample_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.examples.append({
                        "issue": row.get("Issue", ""),
                        "subject": row.get("Subject", ""),
                        "company": row.get("Company", ""),
                        "response": row.get("Response", ""),
                        "product_area": row.get("Product Area", ""),
                        "status": row.get("Status", ""),
                        "request_type": row.get("Request Type", ""),
                    })

            if self.examples:
                tokenized = [
                    ex["issue"].lower().split() for ex in self.examples
                ]
                self.bm25 = BM25Okapi(tokenized)
        except Exception:
            pass

    def select(self, issue: str, domain: str) -> dict | None:
        """
        Find the most similar sample ticket using BM25.
        Prefer same-domain matches. Returns the example dict or None.
        """
        if not self.bm25 or not self.examples:
            return None

        tokenized_query = issue.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Build scored list with domain preference
        scored = []
        for i, (score, ex) in enumerate(zip(scores, self.examples)):
            # Boost same-domain matches
            ex_domain = self._infer_domain(ex)
            domain_bonus = 0.5 if ex_domain == domain else 0.0
            scored.append((score + domain_bonus, i, ex))

        scored.sort(key=lambda x: x[0], reverse=True)

        if scored and scored[0][0] > 0.3:
            return scored[0][2]

        return None

    @staticmethod
    def _infer_domain(example: dict) -> str:
        """Infer domain from example company field."""
        company = example.get("company", "").lower().strip()
        if "hackerrank" in company:
            return "hackerrank"
        if "claude" in company:
            return "claude"
        if "visa" in company:
            return "visa"
        return "unknown"
