from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from typing import Iterable

import chromadb
from openai import OpenAI
from pypdf import PdfReader

from math_tutor.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    TOP_K,
    VECTOR_DB_DIR,
)


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source_name: str
    source_kind: str
    page_label: str


def get_collection():
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def extract_pdf_pages(file_bytes: bytes, filename: str, source_kind: str) -> list[dict]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        normalized = normalize_text(text)
        if normalized:
            pages.append(
                {
                    "text": normalized,
                    "source_name": filename,
                    "source_kind": source_kind,
                    "page_label": f"page {idx}",
                }
            )
    return pages


def extract_text_file(file_bytes: bytes, filename: str, source_kind: str) -> list[dict]:
    decoded = file_bytes.decode("utf-8", errors="ignore")
    normalized = normalize_text(decoded)
    if not normalized:
        return []
    return [
        {
            "text": normalized,
            "source_name": filename,
            "source_kind": source_kind,
            "page_label": "full text",
        }
    ]


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_records(records: Iterable[dict]) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for record in records:
        paragraphs = [p.strip() for p in record["text"].split("\n\n") if p.strip()]
        buffer = ""
        for paragraph in paragraphs:
            candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
            if len(candidate) <= CHUNK_SIZE:
                buffer = candidate
                continue

            if buffer:
                chunks.append(build_chunk(record, buffer))

            if len(paragraph) <= CHUNK_SIZE:
                buffer = paragraph
                continue

            slices = sliding_slices(paragraph, CHUNK_SIZE, CHUNK_OVERLAP)
            for slice_text in slices[:-1]:
                chunks.append(build_chunk(record, slice_text))
            buffer = slices[-1]

        if buffer:
            chunks.append(build_chunk(record, buffer))
    return chunks


def sliding_slices(text: str, chunk_size: int, overlap: int) -> list[str]:
    slices = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        slices.append(text[start : start + chunk_size].strip())
        start += step
    return [slice_text for slice_text in slices if slice_text]


def build_chunk(record: dict, chunk_text: str) -> DocumentChunk:
    fingerprint = hashlib.sha256(
        f'{record["source_name"]}:{record["page_label"]}:{chunk_text}'.encode("utf-8")
    ).hexdigest()
    return DocumentChunk(
        chunk_id=fingerprint,
        text=chunk_text,
        source_name=record["source_name"],
        source_kind=record["source_kind"],
        page_label=record["page_label"],
    )


def embed_texts(
    client: OpenAI,
    texts: list[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[list[float]]:
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def ingest_files(
    client: OpenAI,
    uploaded_files: list,
    source_kind: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict:
    collection = get_collection()
    all_chunks: list[DocumentChunk] = []
    ingested_sources = []

    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        suffix = uploaded_file.name.lower().rsplit(".", maxsplit=1)[-1]

        if suffix == "pdf":
            records = extract_pdf_pages(file_bytes, uploaded_file.name, source_kind)
        else:
            records = extract_text_file(file_bytes, uploaded_file.name, source_kind)

        chunks = chunk_records(records)
        if not chunks:
            continue

        add_chunks(collection, client, chunks, embedding_model)
        all_chunks.extend(chunks)
        ingested_sources.append(uploaded_file.name)

    return {
        "sources": ingested_sources,
        "chunk_count": len(all_chunks),
        "document_count": len(ingested_sources),
    }


def add_chunks(collection, client: OpenAI, chunks: list[DocumentChunk], embedding_model: str) -> None:
    existing_ids = set(collection.get(ids=[chunk.chunk_id for chunk in chunks], include=[]).get("ids", []))
    new_chunks = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]
    if not new_chunks:
        return

    embeddings = embed_texts(client, [chunk.text for chunk in new_chunks], model=embedding_model)
    collection.add(
        ids=[chunk.chunk_id for chunk in new_chunks],
        documents=[chunk.text for chunk in new_chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "source_name": chunk.source_name,
                "source_kind": chunk.source_kind,
                "page_label": chunk.page_label,
            }
            for chunk in new_chunks
        ],
    )


def retrieve_context(
    client: OpenAI,
    query: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = TOP_K,
    where: dict | None = None,
) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    query_embedding = embed_texts(client, [query], model=embedding_model)[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {
            "text": document,
            "metadata": metadata,
            "distance": distance,
        }
        for document, metadata, distance in zip(documents, metadatas, distances)
    ]


def corpus_excerpt(limit: int = 16) -> str:
    collection = get_collection()
    if collection.count() == 0:
        return ""
    payload = collection.get(limit=limit, include=["documents", "metadatas"])
    documents = payload.get("documents", [])
    metadatas = payload.get("metadatas", [])
    blocks = []
    for document, metadata in zip(documents, metadatas):
        label = f'{metadata.get("source_name", "unknown")} ({metadata.get("page_label", "n/a")})'
        blocks.append(f"[{label}]\n{document}")
    return "\n\n".join(blocks)


def collection_stats() -> dict:
    collection = get_collection()
    count = collection.count()
    return {"chunk_count": count}
