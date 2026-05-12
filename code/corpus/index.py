"""
APEX Corpus Index — BM25 + MiniLM + RRF hybrid retrieval.

Supports:
- BM25 keyword search (rank_bm25)
- Semantic search (sentence-transformers all-MiniLM-L6-v2)
- TF-IDF fallback if sentence-transformers unavailable
- Reciprocal Rank Fusion (RRF) to merge results
- Multi-query expanded retrieval
"""

import numpy as np
from rank_bm25 import BM25Okapi

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RETRIEVAL_TOP_K, RETRIEVAL_CANDIDATES


class CorpusIndex:
    """Hybrid BM25 + semantic search index with RRF fusion."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks

        # ── BM25 Index ─────────────────────────────────────────
        tokenized = [c["index_text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

        # ── Semantic Index ─────────────────────────────────────
        self.encoder = None
        self.embeddings = None
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None

        try:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
            texts = [c["index_text"] for c in chunks]
            self.embeddings = self.encoder.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception:
            # Fallback: TF-IDF with sklearn
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
                self._tfidf_vectorizer = TfidfVectorizer(
                    max_features=10000, stop_words="english"
                )
                texts = [c["index_text"] for c in chunks]
                self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(texts)
            except Exception:
                pass

    def _bm25_search(self, query: str, indices: list[int] | None = None,
                     top_n: int = RETRIEVAL_CANDIDATES) -> list[tuple[int, float]]:
        """BM25 search, optionally filtered to specific chunk indices."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        if indices is not None:
            mask = np.zeros(len(scores))
            for idx in indices:
                mask[idx] = 1.0
            scores = scores * mask

        top_indices = np.argsort(scores)[::-1][:top_n]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]

    def _semantic_search(self, query: str, indices: list[int] | None = None,
                         top_n: int = RETRIEVAL_CANDIDATES) -> list[tuple[int, float]]:
        """Semantic search using sentence-transformers or TF-IDF fallback."""
        if self.encoder is not None and self.embeddings is not None:
            q_emb = self.encoder.encode(
                [query], convert_to_numpy=True, normalize_embeddings=True
            )
            # Cosine similarity (embeddings are already normalized)
            scores = np.dot(self.embeddings, q_emb.T).flatten()
        elif self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            from sklearn.metrics.pairwise import cosine_similarity
            q_vec = self._tfidf_vectorizer.transform([query])
            scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        else:
            return []

        if indices is not None:
            mask = np.zeros(len(scores))
            for idx in indices:
                mask[idx] = 1.0
            scores = scores * mask

        top_indices = np.argsort(scores)[::-1][:top_n]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]

    @staticmethod
    def _rrf_merge(result_lists: list[list[tuple[int, float]]],
                   k: int = 60) -> list[tuple[int, float]]:
        """
        Reciprocal Rank Fusion.
        rrf_score(d) = sum over retrievers of 1/(rank + k)
        """
        rrf_scores: dict[int, float] = {}
        for results in result_lists:
            for rank, (doc_idx, _score) in enumerate(results):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (rank + k)

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def retrieve(self, query: str, domain_filter: str | None = None,
                 top_k: int = RETRIEVAL_TOP_K) -> tuple[list[dict], float]:
        """
        Hybrid BM25 + semantic retrieval with RRF fusion.

        Returns:
            (top_k_chunks_with_rrf_score, coverage_score)
        """
        # Filter by domain if specified
        indices = None
        if domain_filter and domain_filter != "unknown":
            indices = [i for i, c in enumerate(self.chunks)
                       if c["domain"] == domain_filter]
            if not indices:
                indices = None  # Fall back to full search

        # Get results from both retrievers
        bm25_results = self._bm25_search(query, indices)
        semantic_results = self._semantic_search(query, indices)

        # RRF merge
        rrf_results = self._rrf_merge([bm25_results, semantic_results])

        # Build output chunks
        top_results = rrf_results[:top_k]
        output_chunks = []
        for doc_idx, rrf_score in top_results:
            chunk = dict(self.chunks[doc_idx])  # copy
            chunk["rrf_score"] = rrf_score
            output_chunks.append(chunk)

        # Coverage score = max(rrf_score) / 0.05, capped at 1.0
        max_rrf = top_results[0][1] if top_results else 0.0
        coverage_score = min(max_rrf / 0.05, 1.0)

        return output_chunks, coverage_score

    def retrieve_expanded(self, original_query: str, expanded_queries: list[str],
                          domain_filter: str | None = None,
                          top_k: int = RETRIEVAL_TOP_K) -> tuple[list[dict], float]:
        """
        Run retrieve() for original + each expanded query.
        Merge all results via RRF across all queries.
        """
        # Filter indices
        indices = None
        if domain_filter and domain_filter != "unknown":
            indices = [i for i, c in enumerate(self.chunks)
                       if c["domain"] == domain_filter]
            if not indices:
                indices = None

        all_result_lists = []

        # Original query
        bm25_orig = self._bm25_search(original_query, indices)
        sem_orig = self._semantic_search(original_query, indices)
        all_result_lists.extend([bm25_orig, sem_orig])

        # Expanded queries
        for eq in expanded_queries:
            if eq and eq.strip():
                bm25_exp = self._bm25_search(eq, indices)
                sem_exp = self._semantic_search(eq, indices)
                all_result_lists.extend([bm25_exp, sem_exp])

        # RRF across all
        rrf_results = self._rrf_merge(all_result_lists)

        top_results = rrf_results[:top_k]
        output_chunks = []
        for doc_idx, rrf_score in top_results:
            chunk = dict(self.chunks[doc_idx])
            chunk["rrf_score"] = rrf_score
            output_chunks.append(chunk)

        max_rrf = top_results[0][1] if top_results else 0.0
        coverage_score = min(max_rrf / 0.05, 1.0)

        return output_chunks, coverage_score
