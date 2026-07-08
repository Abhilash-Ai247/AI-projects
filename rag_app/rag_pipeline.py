"""RAG orchestration: retrieve -> guardrail -> prompt (with history) -> generate.
 
Covers requirements #2-#5:
  #2 top-k retrieval (via Retriever)
  #3 system prompt + citation of sources
  #4 previous chat history folded into the request
  #5 defense against irrelevant queries (guardrail short-circuit)
 
The pipeline is stateless: chat history is passed in by the caller (UI/API), so
multiple instances can run behind a load balancer without shared state.
"""
from __future__ import annotations
 
from dataclasses import dataclass
 
from .llm import GroqClient, LLMClient
from .retriever import Retriever
from .vector_store import SearchHit
 
SYSTEM_PROMPT = """You are a precise assistant that answers questions about PostgreSQL 16 \
using ONLY the provided context passages.
 
Rules:
- Answer strictly from the CONTEXT. If the context does not contain the answer, say you \
don't have enough information from the PostgreSQL documentation.
- Cite sources inline using the bracketed numbers of the passages you used, e.g. [1], [2].
- Be concise and technically accurate. Prefer exact SQL syntax from the context.
- Do not invent options, flags, or behavior that are not in the context."""
 
REFUSAL_MESSAGE = (
    "I can only answer questions about PostgreSQL 16 based on the provided documentation, "
    "and this question doesn't appear to be covered. Try asking about SQL commands "
    "(SELECT, INSERT, CREATE TABLE, ...), indexes, transactions, MVCC, or configuration."
)
 
 
@dataclass
class RAGResponse:
    answer: str
    hits: list[SearchHit]
    used_context: bool          # False when the guardrail refused
 
 
def _format_context(hits: list[SearchHit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(f"[{i}] Source: {h.chunk.doc_title} ({h.chunk.source_url})\n{h.chunk.text}")
    return "\n\n".join(blocks)
 
 
class RAGPipeline:
    def __init__(self, retriever: Retriever | None = None, llm: LLMClient | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or GroqClient()
 
    def answer(
        self,
        query: str,
        history: list[dict] | None = None,
        top_k: int | None = None,
    ) -> RAGResponse:
        history = history or []
        hits = self.retriever.retrieve(query, top_k=top_k)
 
        # Guardrail (req #5): refuse out-of-domain queries before spending an LLM call.
        if not self.retriever.is_relevant(hits):
            return RAGResponse(answer=REFUSAL_MESSAGE, hits=hits, used_context=False)
 
        context = _format_context(hits)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Prior turns (req #4). Only role/content are forwarded.
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append(
            {
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\n"
                "Answer using only the context above and cite sources with [n].",
            }
        )
 
        answer = self.llm.chat(messages)
        return RAGResponse(answer=answer, hits=hits, used_context=True)
 
 
def sources_block(hits: list[SearchHit]) -> str:
    """Human-readable, de-duplicated source list for display under an answer."""
    seen: dict[str, str] = {}
    for h in hits:
        seen.setdefault(h.chunk.source_url, h.chunk.doc_title)
    lines = [f"- [{title}]({url})" for url, title in seen.items()]
    return "\n".join(lines)