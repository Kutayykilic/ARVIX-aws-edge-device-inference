"""Milvus vector database utilities."""

import logging
from typing import Optional

from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)

from src.common.config import MilvusSettings, get_settings

logger = logging.getLogger(__name__)

_connected = False


def connect(settings: Optional[MilvusSettings] = None):
    """Connect to Milvus (idempotent)."""
    global _connected
    if _connected:
        return
    settings = settings or get_settings().milvus
    connections.connect(host=settings.host, port=settings.port)
    _connected = True
    logger.info(f"Connected to Milvus at {settings.host}:{settings.port}")


def create_visual_summaries_collection(settings: Optional[MilvusSettings] = None) -> Collection:
    """Create the visual_summaries collection if it doesn't exist."""
    settings = settings or get_settings().milvus
    connect(settings)
    name = settings.collection_visual_summaries

    if utility.has_collection(name):
        logger.info(f"Collection '{name}' already exists")
        return Collection(name)

    fields = [
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="paper_id", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="figure_label", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="caption", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="summary", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="diagram_type", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=settings.embedding_dim),
        FieldSchema(name="page_number", dtype=DataType.INT16),
        FieldSchema(name="created_at", dtype=DataType.INT64),
    ]
    schema = CollectionSchema(fields, description="Visual summaries from arXiv paper diagrams")
    collection = Collection(name, schema)

    # Create index on embedding field
    collection.create_index(
        field_name="embedding",
        index_params={
            "index_type": settings.index_type,
            "metric_type": settings.metric_type,
            "params": {"nlist": 128},
        },
    )
    logger.info(f"Created collection '{name}' with IVF_FLAT index")
    return collection


def create_text_chunks_collection(settings: Optional[MilvusSettings] = None) -> Collection:
    """Create the text_chunks collection if it doesn't exist."""
    settings = settings or get_settings().milvus
    connect(settings)
    name = settings.collection_text_chunks

    if utility.has_collection(name):
        logger.info(f"Collection '{name}' already exists")
        return Collection(name)

    fields = [
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=128),
        FieldSchema(name="paper_id", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="chunk_text", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="section_title", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="chunk_index", dtype=DataType.INT32),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=settings.embedding_dim),
        FieldSchema(name="page_number", dtype=DataType.INT16),
        FieldSchema(name="created_at", dtype=DataType.INT64),
    ]
    schema = CollectionSchema(fields, description="Text chunks from arXiv papers")
    collection = Collection(name, schema)

    collection.create_index(
        field_name="embedding",
        index_params={
            "index_type": settings.index_type,
            "metric_type": settings.metric_type,
            "params": {"nlist": 256},
        },
    )
    logger.info(f"Created collection '{name}' with IVF_FLAT index")
    return collection


def insert_visual_summary(collection: Collection, data: dict):
    """Insert a visual summary record."""
    collection.insert([
        [data["id"]],
        [data["paper_id"]],
        [data["figure_label"]],
        [data["caption"]],
        [data["summary"]],
        [data["diagram_type"]],
        [data["embedding"]],
        [data["page_number"]],
        [data["created_at"]],
    ])
    collection.flush()
    logger.info(f"Inserted visual summary: {data['id']}")


def insert_text_chunks(collection: Collection, records: list[dict]):
    """Insert text chunk records in batch."""
    if not records:
        return
    collection.insert([
        [r["id"] for r in records],
        [r["paper_id"] for r in records],
        [r["chunk_text"] for r in records],
        [r["section_title"] for r in records],
        [r["chunk_index"] for r in records],
        [r["embedding"] for r in records],
        [r["page_number"] for r in records],
        [r["created_at"] for r in records],
    ])
    collection.flush()
    logger.info(f"Inserted {len(records)} text chunks")


def search_vectors(
    collection: Collection,
    query_vector: list[float],
    top_k: int = 5,
    output_fields: list[str] = None,
) -> list:
    """Search for similar vectors in a collection."""
    collection.load()
    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "COSINE", "params": {"nprobe": 16}},
        limit=top_k,
        output_fields=output_fields or [],
    )
    return results[0] if results else []
