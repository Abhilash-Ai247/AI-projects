"""Embedding abstraction.
 
`Embedder` is an interface so the retrieval core is decoupled from the concrete
model/provider. Today it's a local BAAI/bge model; swapping to a hosted
embedding service later means adding one subclass, no pipeline changes.
 
bge models need an instruction prefix on the *query* side (not the passage
side) for best retrieval quality -- handled here so callers don't have to know.
"""
from __future__ import annotations
 
from abc import ABC, abstractmethod
from functools import lru_cache
 
import numpy as np
 
from .config import CONFIG
 
# Recommended prefix from the bge model card for retrieval queries.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
 
 
class Embedder(ABC):
    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimensionality (needed to build the FAISS index)."""
 
    @abstractmethod
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed corpus chunks. Returns L2-normalized float32 array [n, dim]."""
 
    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query. Returns L2-normalized float32 array [dim]."""
 
 
class LocalBGEEmbedder(Embedder):
    """Local sentence-transformers embedder (default: BAAI/bge-base-en-v1.5)."""
 
    def __init__(self, model_name: str | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer
 
        self.model_name = model_name or CONFIG.embedding_model
        self._model = SentenceTransformer(self.model_name)
        self._batch_size = batch_size
        self._use_prefix = "bge" in self.model_name.lower()
 
    @property
    def dim(self) -> int:
        return self._model.get_sentence_embedding_dimension()
 
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)
 
    def embed_query(self, text: str) -> np.ndarray:
        q = (BGE_QUERY_PREFIX + text) if self._use_prefix else text
        return self._encode([q])[0]
 
    def _encode(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True -> vectors are L2-normalized, so inner product
        # over the FAISS index equals cosine similarity.
        vecs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vecs.astype("float32")
 
 
@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide singleton so the model loads once (expensive)."""
    return LocalBGEEmbedder()
 