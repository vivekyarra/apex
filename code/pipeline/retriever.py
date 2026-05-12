"""
APEX Pipeline Stage 2 — Hybrid Retrieval + Multi-Hop + LLM Reranking.

Uses the CorpusIndex for initial retrieval, with optional second hop
for low-coverage queries and LLM-based reranking for precision.
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RETRIEVAL_TOP_K, MODEL_FAST, MAX_TOKENS_FAST,
    MULTIHOP_COVERAGE_THRESHOLD, MAX_HOPS,
)
from corpus.index import CorpusIndex
from utils.llm import call_llm, parse_json_response
from utils.cache import Cache
from config import DATA_DIR


def retrieve(issue: str, analysis: dict, index: CorpusIndex,
             cache: Cache) -> dict:
    """
    Hybrid retrieval with multi-hop and LLM reranking.

    Returns: {
        chunks: list[dict],
        coverage_score: float,
        hop_count: int,
        reranked: bool,
    }
    """
    subject = analysis.get("primary_intent", "")
    domain = analysis.get("domain", "unknown")
    expanded = analysis.get("expanded_queries", [])

    # ── PHASE 2 OVERRIDE: Visa RAG Bypass ──────────────────────
    if domain == "visa":
        visa_dir = DATA_DIR / "visa"
        visa_texts = []
        if visa_dir.exists():
            for filepath in visa_dir.rglob("*.txt"):
                try:
                    content = filepath.read_text(encoding="utf-8")
                    visa_texts.append(f"--- Document: {filepath.name} ---\n{content}")
                except Exception:
                    pass
        raw_text = "\n\n".join(visa_texts)
        return {
            "chunks": [{"title": "All Visa Documents", "chunk_title": "Full Context", "chunk_text": raw_text}],
            "coverage_score": 1.0,
            "hop_count": 0,
            "reranked": False,
        }

    # ── STEP 1 — First hop ─────────────────────────────────────
    query = f"{issue} {subject}".strip()
    chunks, coverage_score = index.retrieve_expanded(
        original_query=query,
        expanded_queries=expanded,
        domain_filter=domain if domain != "unknown" else None,
        top_k=RETRIEVAL_TOP_K,
    )
    hop_count = 1

    # ── STEP 2 — Coverage check + second hop ───────────────────
    if coverage_score < MULTIHOP_COVERAGE_THRESHOLD and hop_count < MAX_HOPS:
        # Use LLM to reformulate query
        reformulation_prompt = (
            f"The search query returned low-confidence results for a support corpus. "
            f"Generate a single better search query (just the query text, no JSON) "
            f"that would find documentation about this issue:\n\n"
            f"Original issue: {issue}\n"
            f"Domain: {domain}"
        )
        reformulated = call_llm(
            prompt=reformulation_prompt,
            system="Output only the search query text, nothing else.",
            model=MODEL_FAST,
            cache=cache,
            max_tokens=100,
            json_mode=False,
        ).strip().strip('"').strip("'")

        # Second hop: open search (no domain filter)
        second_chunks, second_coverage = index.retrieve(
            query=reformulated,
            domain_filter=None,  # open search
            top_k=RETRIEVAL_TOP_K,
        )

        # Merge: combine both result sets, deduplicate by id, re-sort by rrf_score
        seen_ids = set()
        merged = []
        for c in chunks + second_chunks:
            if c["id"] not in seen_ids:
                seen_ids.add(c["id"])
                merged.append(c)

        merged.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)
        chunks = merged[:RETRIEVAL_TOP_K]
        coverage_score = max(coverage_score, second_coverage)
        hop_count = 2

    # ── STEP 3 — LLM Reranking ────────────────────────────────
    reranked = False
    if len(chunks) > 5:
        reranked = _llm_rerank(issue, chunks, cache)

    return {
        "chunks": chunks,
        "coverage_score": coverage_score,
        "hop_count": hop_count,
        "reranked": reranked,
    }


def _llm_rerank(issue: str, chunks: list[dict], cache: Cache) -> bool:
    """
    LLM scores each chunk on 0-3 relevance, re-sorts by combined score.
    Returns True if reranking was applied.
    """
    # Build chunk summaries for reranking
    chunk_summaries = []
    for i, c in enumerate(chunks[:10]):  # Rerank top 10
        text_preview = c["chunk_text"][:200]
        chunk_summaries.append(
            f"[{i}] {c['title']} > {c['chunk_title']}: {text_preview}"
        )

    rerank_prompt = (
        f"Rate each document's relevance to the support query on a 0-3 scale:\n"
        f"0 = not relevant, 1 = tangentially relevant, 2 = relevant, 3 = directly answers\n\n"
        f"Query: {issue}\n\n"
        f"Documents:\n" + "\n".join(chunk_summaries) + "\n\n"
        f'Output JSON: {{"scores": [<score for doc 0>, <score for doc 1>, ...]}}'
    )

    response_text = call_llm(
        prompt=rerank_prompt,
        system="You are a document relevance scorer. Output only valid JSON.",
        model=MODEL_FAST,
        cache=cache,
        max_tokens=200,
        json_mode=True,
    )

    result = parse_json_response(response_text)
    scores = result.get("scores", [])

    if not scores or len(scores) < len(chunks[:10]):
        return False

    try:
        # Combine rerank score with RRF score
        for i, c in enumerate(chunks[:10]):
            if i < len(scores):
                rerank_score = float(scores[i]) / 3.0  # Normalize to 0-1
                rrf = c.get("rrf_score", 0.01)
                c["combined_score"] = rerank_score * 0.6 + rrf * 100 * 0.4
            else:
                c["combined_score"] = c.get("rrf_score", 0)

        # Set combined_score for remaining chunks
        for c in chunks[10:]:
            c["combined_score"] = c.get("rrf_score", 0)

        chunks.sort(key=lambda x: x.get("combined_score", 0), reverse=True)
        return True
    except (ValueError, TypeError):
        return False
