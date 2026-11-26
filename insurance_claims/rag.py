from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastembed import TextEmbedding

from insurance_claims.config import CHROMA_DIR, DOCS_DIR
from insurance_claims.claims import extract_pdf_pages

CLAUSE_RE = re.compile(
    r"(?im)^\s*((?:[A-Z]-\d+(?:\.\d+)?|(?:cl[áa]usula|art[ií]culo|"
    r"apartado|secci[oó]n)\s+[\w.-]+)[^\n]*)"
)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class MultilingualEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        self._model = TextEmbedding(model_name=EMBEDDING_MODEL)

    def __call__(self, input: Documents) -> Embeddings:
        return [embedding.tolist() for embedding in self._model.embed(input)]

    def name(self) -> str:
        return "fastembed_paraphrase_multilingual_minilm_l12_v2"

    def get_config(self) -> dict[str, str]:
        return {"model_name": EMBEDDING_MODEL}

    @staticmethod
    def build_from_config(config: dict[str, str]) -> "MultilingualEmbeddingFunction":
        if config.get("model_name") != EMBEDDING_MODEL:
            raise ValueError(f"Modelo de embeddings no soportado: {config.get('model_name')!r}.")
        return MultilingualEmbeddingFunction()


def extract_pdf_chunks(docs_dir: Path = DOCS_DIR, chunk_size: int = 1100) -> list[dict[str, Any]]:
    if chunk_size < 200:
        raise ValueError("chunk_size debe ser al menos 200 caracteres.")

    chunks: list[dict[str, Any]] = []
    for path in sorted(docs_dir.glob("*.pdf")):
        for page_number, text in enumerate(extract_pdf_pages(path), start=1):
            if not text.strip():
                raise ValueError(f"No se pudo extraer texto de {path.name}, página {page_number}.")
            headings = list(CLAUSE_RE.finditer(text))
            sections = [
                (
                    match,
                    text[match.start() : headings[index + 1].start()]
                    if index + 1 < len(headings)
                    else text[match.start() :],
                )
                for index, match in enumerate(headings)
            ]
            if not sections:
                sections = [(None, text)]

            for heading, section_text in sections:
                heading_text = heading.group(1).strip() if heading else ""
                clause_match = re.match(r"[A-Z]-\d+(?:\.\d+)?", heading_text)
                clause = (
                    clause_match.group(0)
                    if clause_match
                    else heading_text or f"Texto de condiciones, página {page_number}"
                )
                for offset in range(0, len(section_text), chunk_size - 150):
                    excerpt = section_text[offset : offset + chunk_size].strip()
                    if not excerpt:
                        continue
                    chunk_id = hashlib.sha256(
                        f"{path.name}:{page_number}:{clause}:{offset}:{excerpt}".encode("utf-8")
                    ).hexdigest()
                    chunks.append(
                        {
                            "id": chunk_id,
                            "text": excerpt,
                            "metadata": {
                                "document": path.name,
                                "page": page_number,
                                "clause": clause,
                            },
                        }
                    )
    if not chunks:
        raise FileNotFoundError(f"No se encontraron PDFs legibles en {docs_dir}.")
    return chunks


class PolicyKnowledgeBase:
    def __init__(self) -> None:
        embedding_function = MultilingualEmbeddingFunction()
        self._client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self._collection = self._client.get_or_create_collection(
            name="condiciones_aseguradora_norte",
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        self._index_documents()

    def _index_documents(self) -> None:
        chunks = extract_pdf_chunks()
        existing_ids = set(self._collection.get(include=[])["ids"])
        expected_ids = {chunk["id"] for chunk in chunks}
        stale_ids = existing_ids - expected_ids
        if stale_ids:
            self._collection.delete(ids=sorted(stale_ids))
        missing_chunks = [chunk for chunk in chunks if chunk["id"] not in existing_ids]
        if missing_chunks:
            self._collection.add(
                ids=[chunk["id"] for chunk in missing_chunks],
                documents=[chunk["text"] for chunk in missing_chunks],
                metadatas=[chunk["metadata"] for chunk in missing_chunks],
            )

    def search(
        self,
        query: str,
        limit: int = 4,
        documents: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("La consulta RAG no puede estar vacía.")
        filters = {"document": {"$in": documents}} if documents else None
        result = self._collection.query(
            query_texts=[query],
            n_results=min(limit, self._collection.count()),
            include=["documents", "metadatas", "distances"],
            where=filters,
        )
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        return [
            {
                "document": metadata["document"],
                "page": metadata["page"],
                "clause": metadata["clause"],
                "excerpt": document,
                "distance": distance,
            }
            for document, metadata, distance in zip(documents, metadatas, distances)
        ]
