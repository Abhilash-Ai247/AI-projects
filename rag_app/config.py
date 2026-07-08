"""Central, env-driven configuration.
 
Every tunable (models, chunking, retrieval, paths) is read from the environment
so the app can be reconfigured for a larger corpus or different backend without
touching code -- a prerequisite for scaling.
"""
from __future__ import annotations
 
import os
from dataclasses import dataclass
from pathlib import Path
 
from dotenv import load_dotenv
 
load_dotenv()
 
 
def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))
 
 
def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))
 
 
@dataclass(frozen=True)
class Config:
    # LLM (Groq serves open-weight models: Llama, Qwen, Gemma, ...)
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
 
    # Embeddings (local sentence-transformers model, no API needed)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
 
    # Retrieval
    top_k: int = _int("TOP_K", 4)
    relevance_threshold: float = _float("RELEVANCE_THRESHOLD", 0.35)
 
    # Chunking
    chunk_size: int = _int("CHUNK_SIZE", 800)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 120)
 
    # Paths
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    index_dir: Path = Path(os.getenv("INDEX_DIR", "data/index"))
 
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"
 
    def ensure_dirs(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
 
 
CONFIG = Config()