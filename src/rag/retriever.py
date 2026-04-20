"""
RAG Pipeline — LlamaIndex + FAISS + BGE-small embeddings.

Design decisions:
- BGE-small (BAAI/bge-small-en-v1.5): best-in-class small embedding model,
  fully local, 33M parameters, outperforms many larger models on retrieval tasks.
- FAISS for vector storage: battle-tested, CPU-friendly, no server required.
- LlamaIndex abstracts the chunking + embedding + retrieval loop cleanly.
- We index our business context docs once and persist the FAISS index to disk.
  Subsequent calls load from disk — no re-embedding on every query.

Key principle: RAG provides GROUNDING for the LLM.
The LLM must cite retrieved evidence in its output — no free-form generation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import faiss
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    Settings,
    load_index_from_storage,
)
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from loguru import logger

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
DOCS_DIR = ROOT / "docs" / "business_context"
INDEX_DIR = ROOT / "data" / "processed" / "faiss_index"

# ── Embedding model config ─────────────────────────────────────────────────────
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384   # BGE-small output dimension
TOP_K = 4         # number of documents to retrieve per query


# ── Index builder ──────────────────────────────────────────────────────────────

def _configure_settings() -> None:
    """
    Configure LlamaIndex global settings.
    We set embed model here and deliberately leave llm=None because
    the LLM is handled separately (Ollama layer) — RAG is retrieval-only.
    """
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=EMBED_MODEL_NAME,
        cache_folder=str(ROOT / "data" / "models"),
    )
    Settings.llm = None  # No LLM in RAG layer — decoupled by design
    Settings.chunk_size = 512
    Settings.chunk_overlap = 64


def build_index(force_rebuild: bool = False) -> VectorStoreIndex:
    """
    Build or load FAISS index from business context documents.

    Steps:
    1. Load .md files from docs/business_context/
    2. Chunk them (512 tokens, 64 overlap)
    3. Embed with BGE-small
    4. Store in FAISS flat index (exact search, appropriate for small corpora)
    5. Persist to disk

    The flat FAISS index does exact nearest-neighbor — no approximation.
    For >100k vectors you'd switch to IVF or HNSW for speed.
    """
    _configure_settings()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # LlamaIndex FAISS persistence note:
    # storage_context.persist() saves docstore/index metadata as JSON but NOT
    # the FAISS binary vectors. The binary must be saved/loaded separately via
    # vector_store.persist() / FaissVectorStore.from_persist_path().
    FAISS_BINARY = INDEX_DIR / "faiss.index"

    if not force_rebuild and FAISS_BINARY.exists() and (INDEX_DIR / "docstore.json").exists():
        logger.info("Loading existing FAISS index from disk…")
        try:
            vector_store = FaissVectorStore.from_persist_path(str(FAISS_BINARY))
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                persist_dir=str(INDEX_DIR),
            )
            index = load_index_from_storage(storage_context)
            # Smoke-test to catch stale/corrupt index early
            index.as_retriever(similarity_top_k=1).retrieve("test")
            return index
        except Exception as e:
            logger.warning(f"Existing index is stale or corrupt ({e}). Rebuilding…")
            # Fall through to rebuild below

    logger.info(f"Building FAISS index from documents in {DOCS_DIR}…")
    documents = SimpleDirectoryReader(
        input_dir=str(DOCS_DIR),
        required_exts=[".md"],
        recursive=False,
    ).load_data()

    if not documents:
        raise ValueError(f"No .md documents found in {DOCS_DIR}")

    logger.info(f"Loaded {len(documents)} documents for indexing")

    faiss_index = faiss.IndexFlatL2(EMBED_DIM)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True,
    )
    # Persist FAISS binary separately (the actual vectors)
    vector_store.persist(persist_path=str(FAISS_BINARY))
    # Persist metadata (docstore, index store)
    index.storage_context.persist(persist_dir=str(INDEX_DIR))
    logger.info(f"Index built and persisted to {INDEX_DIR}")
    return index


# ── Retriever ──────────────────────────────────────────────────────────────────

class BusinessContextRetriever:
    """
    Retrieves relevant business context passages for a given analytical query.

    Usage pattern:
        retriever = BusinessContextRetriever()
        results = retriever.retrieve("Why did CAC spike above €70?")
        for r in results:
            print(r.text, r.score)
    """

    def __init__(self, top_k: int = TOP_K, force_rebuild: bool = False):
        self.top_k = top_k
        self._index = build_index(force_rebuild=force_rebuild)
        self._retriever = self._index.as_retriever(similarity_top_k=top_k)

    def retrieve(self, query: str) -> List[NodeWithScore]:
        """
        Retrieve top-k relevant passages for the query.

        Returns LlamaIndex NodeWithScore objects.
        Each has .text (the chunk) and .score (cosine similarity).
        """
        logger.debug(f"RAG query: '{query[:80]}…'")
        nodes = self._retriever.retrieve(query)
        top_score = f"{nodes[0].score:.3f}" if nodes and nodes[0].score is not None else "N/A"
        logger.info(f"Retrieved {len(nodes)} passages (top score: {top_score})")
        return nodes

    def retrieve_as_dicts(self, query: str) -> List[dict]:
        """
        Retrieve and return as JSON-serializable dicts for downstream modules.
        """
        nodes = self.retrieve(query)
        return [
            {
                "text": node.text,
                "score": round(float(node.score), 4) if node.score else 0.0,
                "source": node.metadata.get("file_name", "unknown"),
                "page_label": node.metadata.get("page_label", ""),
            }
            for node in nodes
        ]

    def retrieve_text_only(self, query: str) -> str:
        """
        Returns all retrieved passages concatenated into a single string.
        Useful for direct injection into LLM prompts.
        """
        passages = self.retrieve_as_dicts(query)
        if not passages:
            return "No relevant business context found."
        return "\n\n---\n\n".join(
            f"[Source: {p['source']} | Relevance: {p['score']}]\n{p['text']}"
            for p in passages
        )


if __name__ == "__main__":
    retriever = BusinessContextRetriever()
    query = "Why did conversion rate drop and CAC increase?"
    passages = retriever.retrieve_as_dicts(query)
    for i, p in enumerate(passages, 1):
        print(f"\n--- Passage {i} (score: {p['score']}) [{p['source']}] ---")
        print(p["text"][:300])
