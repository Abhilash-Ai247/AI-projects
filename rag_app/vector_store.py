"""Vector store abstraction + FAISS implementation.
 
`VectorStore` is the seam that keeps the rest of the app independent of the
storage backend. FAISS (local file) is the default; a PgVectorStore or
QdrantStore could be dropped in later by implementing the same three methods.
"""
from __future__ import annotations
 
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
 
import numpy as np
 
 
@dataclass
class Chunk:
    """A retrievable unit of text plus its provenance (for citations)."""
    chunk_id: str
    text: str
    source_url: str
    doc_title: str
 
 
@dataclass
class SearchHit:
    chunk: Chunk
    score: float          # cosine similarity in [-1, 1]
 
 
class VectorStore(ABC):
    @abstractmethod
    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None: ...
 
    @abstractmethod
    def search(self, query_vec: np.ndarray, top_k: int) -> list[SearchHit]: ...
 
    @abstractmethod
    def save(self) -> None: ...
 
    @abstractmethod
    def load(self) -> None: ...
 
    @abstractmethod
    def __len__(self) -> int: ...
 
 
class FaissVectorStore(VectorStore):
    """Flat inner-product index over L2-normalized vectors == cosine similarity.
 
    Flat is exact and ideal for this corpus size. For millions of vectors,
    swap to an IVF/HNSW index here without changing any caller.
    """
 
    def __init__(self, dim: int, index_dir: Path):
        import faiss
 
        self._faiss = faiss
        self.dim = dim
        self.index_dir = Path(index_dir)
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []
 
    @property
    def _index_path(self) -> Path:
        return self.index_dir / "faiss.index"
 
    @property
    def _meta_path(self) -> Path:
        return self.index_dir / "chunks.jsonl"
 
    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("vectors and chunks length mismatch")
        self.index.add(vectors.astype("float32"))
        self.chunks.extend(chunks)
 
    def search(self, query_vec: np.ndarray, top_k: int) -> list[SearchHit]:
        if len(self.chunks) == 0:
            return []
        q = query_vec.reshape(1, -1).astype("float32")
        k = min(top_k, len(self.chunks))
        scores, idxs = self.index.search(q, k)
        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            hits.append(SearchHit(chunk=self.chunks[idx], score=float(score)))
        return hits
 
    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self.index, str(self._index_path))
        with self._meta_path.open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
 
    def load(self) -> None:
        if not self._index_path.exists() or not self._meta_path.exists():
            raise FileNotFoundError(
                f"No index found in {self.index_dir}. Run `python -m rag_app.ingest` first."
            )
        self.index = self._faiss.read_index(str(self._index_path))
        self.chunks = []
        with self._meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(Chunk(**json.loads(line)))
 
    def __len__(self) -> int:
        return len(self.chunks)