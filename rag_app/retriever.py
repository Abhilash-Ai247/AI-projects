"""Top-k retrieval + the irrelevant-query guardrail.
 
The retriever is a thin, stateless layer over an Embedder + VectorStore, so it
can be instantiated per-request behind a scaled API. The guardrail is a simple,
explainable relevance check: if the best chunk's cosine similarity is below a
threshold, the query is deemed out-of-domain and generation is skipped.
"""
from __future__ import annotations
 
from .config import CONFIG
from .embeddings import Embedder, get_embedder
from .vector_store import FaissVectorStore, SearchHit, VectorStore
 
 
class Retriever:
    def __init__(self, store: VectorStore | None = None, embedder: Embedder | None = None):
        self.embedder = embedder or get_embedder()
        if store is None:
            store = FaissVectorStore(dim=self.embedder.dim, index_dir=CONFIG.index_dir)
            store.load()
        self.store = store
 
    def retrieve(self, query: str, top_k: int | None = None) -> list[SearchHit]:
        k = top_k or CONFIG.top_k
        q_vec = self.embedder.embed_query(query)
        return self.store.search(q_vec, k)
 
    def is_relevant(self, hits: list[SearchHit], threshold: float | None = None) -> bool:
        """True if the top hit clears the relevance floor (guardrail, req #5)."""
        thr = CONFIG.relevance_threshold if threshold is None else threshold
        return bool(hits) and hits[0].score >= thr