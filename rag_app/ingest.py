"""Ingestion pipeline: fetch -> parse -> chunk -> embed -> index.
 
Run as:  python -m rag_app.ingest
 
Design notes for scale:
- Raw HTML is cached to disk, so re-running is cheap and network-free (idempotent).
- Embedding is batched inside the Embedder.
- The heavy objects (model, index) are built once; the same code path works for
  35 docs or 35k -- only the FAISS index type would change for very large corpora.
"""
from __future__ import annotations
 
import hashlib
import re
from pathlib import Path
 
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
 
from .chunking import chunk_text
from .config import CONFIG
from .documents import DOC_URLS
from .embeddings import get_embedder
from .vector_store import Chunk, FaissVectorStore
 
_HEADERS = {"User-Agent": "Mozilla/5.0 (RAG case study ingestion)"}
 
 
def _cache_path(url: str) -> Path:
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    return CONFIG.raw_dir / f"{h}.html"
 
 
def fetch(url: str) -> str:
    """Fetch a URL, caching the raw HTML so re-runs are offline & idempotent."""
    cached = _cache_path(url)
    if cached.exists():
        return cached.read_text(encoding="utf-8")
    resp = requests.get(url, headers=_HEADERS, timeout=30)
    resp.raise_for_status()
    cached.write_text(resp.text, encoding="utf-8")
    return resp.text
 
 
def parse(html: str) -> tuple[str, str]:
    """Extract (title, clean_text) from a PostgreSQL doc page."""
    soup = BeautifulSoup(html, "lxml")
    # PostgreSQL docs put the page body in <div class="sect1"> / <div id="docContent">;
    # fall back to <body>. Strip nav, header, and footer chrome.
    for tag in soup.select("nav, header, footer, .navheader, .navfooter"):
        tag.decompose()
 
    title_el = soup.find("title")
    title = title_el.get_text(strip=True) if title_el else "PostgreSQL doc"
    # Trim the trailing "..." site suffix PostgreSQL adds to <title>.
    title = re.sub(r"\s*\|.*$", "", title).strip()
 
    main = soup.find(id="docContent") or soup.find("div", class_="sect1") or soup.body or soup
    text = main.get_text(separator="\n")
    # Collapse excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text
 
 
def build_index() -> FaissVectorStore:
    CONFIG.ensure_dirs()
    embedder = get_embedder()
    store = FaissVectorStore(dim=embedder.dim, index_dir=CONFIG.index_dir)
 
    all_chunks: list[Chunk] = []
    failed: list[str] = []
    for url in tqdm(DOC_URLS, desc="Parsing docs"):
        try:
            html = fetch(url)
        except requests.HTTPError as e:
            # Skip a bad URL (e.g. 404) instead of aborting the whole ingest.
            failed.append(f"{url} ({e.response.status_code})")
            continue
        title, text = parse(html)
        for i, piece in enumerate(chunk_text(text, CONFIG.chunk_size, CONFIG.chunk_overlap)):
            all_chunks.append(
                Chunk(
                    chunk_id=f"{url}#{i}",
                    text=piece,
                    source_url=url,
                    doc_title=title,
                )
            )
 
    if failed:
        print(f"WARNING: skipped {len(failed)} unreachable doc(s):")
        for f in failed:
            print(f"  - {f}")
 
    print(f"Embedding {len(all_chunks)} chunks from {len(DOC_URLS)} documents...")
    vectors = embedder.embed_passages([c.text for c in all_chunks])
    store.add(vectors, all_chunks)
    store.save()
    print(f"Index built: {len(store)} chunks -> {CONFIG.index_dir}")
    return store
 
 
if __name__ == "__main__":
    build_index()
 
 