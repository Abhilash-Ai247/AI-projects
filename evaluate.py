"""Minimal evaluation script (requirement #7).
 
Metrics:
  - Recall@k  : fraction of questions where at least one ground-truth source URL
                appears among the top-k retrieved chunks' source docs.
  - Answer cosine similarity : cosine between the embedding of the generated
                answer and the reference answer (same local bge model).
  - Guardrail accuracy : whether out-of-domain questions are correctly refused.
 
Run:  python evaluate.py            (retrieval + guardrail only, no API needed)
      python evaluate.py --with-llm (also generate answers + answer similarity)
"""
from __future__ import annotations
 
import argparse
import json
from pathlib import Path
 
import numpy as np
 
from rag_app.config import CONFIG
from rag_app.embeddings import get_embedder
from rag_app.retriever import Retriever
 
QA_PATH = CONFIG.data_dir / "qa_dataset.json"
 
 
def load_qa() -> list[dict]:
    data = json.loads(Path(QA_PATH).read_text(encoding="utf-8"))
    return data["questions"]
 
 
def recall_at_k(retriever: Retriever, questions: list[dict], k: int) -> float:
    hits_count = 0
    considered = 0
    for q in questions:
        if not q.get("in_domain", True):
            continue
        considered += 1
        results = retriever.retrieve(q["question"], top_k=k)
        retrieved_urls = {h.chunk.source_url for h in results}
        if set(q["relevant_docs"]) & retrieved_urls:
            hits_count += 1
    return hits_count / considered if considered else 0.0
 
 
def guardrail_accuracy(retriever: Retriever, questions: list[dict], k: int) -> float:
    correct = 0
    for q in questions:
        results = retriever.retrieve(q["question"], top_k=k)
        predicted_in_domain = retriever.is_relevant(results)
        if predicted_in_domain == q.get("in_domain", True):
            correct += 1
    return correct / len(questions) if questions else 0.0
 
 
def answer_similarity(questions: list[dict], k: int) -> float:
    """Generate answers with the LLM and compare to references via cosine."""
    from rag_app.rag_pipeline import RAGPipeline
 
    embedder = get_embedder()
    pipeline = RAGPipeline()
    sims = []
    for q in questions:
        if not q.get("in_domain", True):
            continue
        resp = pipeline.answer(q["question"], top_k=k)
        gen_vec = embedder.embed_query(resp.answer)
        ref_vec = embedder.embed_query(q["reference_answer"])
        sims.append(float(np.dot(gen_vec, ref_vec)))  # vectors are L2-normalized
        print(f"  Q{q['id']}: cosine={sims[-1]:.3f}")
    return float(np.mean(sims)) if sims else 0.0
 
 
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-llm", action="store_true", help="also evaluate answer similarity via Groq")
    parser.add_argument("--k", type=int, default=CONFIG.top_k)
    args = parser.parse_args()
 
    questions = load_qa()
    retriever = Retriever()
 
    print(f"Loaded {len(questions)} QA items. Index size: {len(retriever.store)} chunks.\n")
 
    r_at_k = recall_at_k(retriever, questions, args.k)
    g_acc = guardrail_accuracy(retriever, questions, args.k)
 
    print("=== Retrieval / Guardrail ===")
    print(f"Recall@{args.k}          : {r_at_k:.3f}")
    print(f"Guardrail accuracy    : {g_acc:.3f}")
 
    if args.with_llm:
        print("\n=== Answer similarity (embedding cosine) ===")
        ans_sim = answer_similarity(questions, args.k)
        print(f"\nMean answer cosine    : {ans_sim:.3f}")
 
 
if __name__ == "__main__":
    main()