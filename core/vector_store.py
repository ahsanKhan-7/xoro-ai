"""Chroma vector store, one collection per video.

Earlier versions wrote every video into one shared collection, so a question about the second
video could retrieve chunks from the first. Each transcript now gets its own collection, named
from a hash of its text, and rebuilding the same video replaces its chunks instead of adding
duplicates.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = os.getenv("XORO_VECTOR_DIR", "vector_db")
EMBEDDING_MODEL = os.getenv("XORO_EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def get_embeddings() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})


def collection_name_for(text: str) -> str:
    return "video_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def split_plain_transcript(transcript: str) -> list[Document]:
    """Fallback when no timestamps are available."""
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_text(transcript)
    return [Document(page_content=c, metadata={"chunk_index": i}) for i, c in enumerate(chunks)]


def build_vector_store(docs: Sequence[Document], collection: str, embeddings: Embeddings | None = None,
                       persist_directory: str | None = CHROMA_DIR) -> Chroma:
    store = Chroma(collection_name=collection, embedding_function=embeddings or get_embeddings(),
                   persist_directory=persist_directory)
    store.reset_collection()  # rebuilding the same video must not duplicate its chunks
    if docs:
        store.add_documents(list(docs), ids=[f"{collection}-{d.metadata['chunk_index']}" for d in docs])
    return store


def load_vector_store(collection: str, embeddings: Embeddings | None = None,
                      persist_directory: str | None = CHROMA_DIR) -> Chroma:
    return Chroma(collection_name=collection, embedding_function=embeddings or get_embeddings(),
                  persist_directory=persist_directory)


def dense_search(store: Chroma):
    """Adapter for HybridRetriever: (query, k) -> documents."""
    return lambda query, k: store.similarity_search(query, k=k)
