"""Retrieval from Milvus: text chunks and visual summaries."""

import logging
from typing import Optional

from src.common.config import get_settings
from src.common.embeddings import embed_text
from src.common.milvus_utils import (
    connect,
    search_vectors,
    create_visual_summaries_collection,
    create_text_chunks_collection,
)

logger = logging.getLogger(__name__)


def retrieve(question: str, top_k: int = 5) -> dict:
    """Retrieve relevant text chunks and visual summaries for a question.

    Returns:
        dict with keys: text_results, visual_results, all_paper_ids
    """
    connect()
    query_embedding = embed_text(question)

    # Search text chunks
    text_collection = create_text_chunks_collection()
    text_results = search_vectors(
        text_collection,
        query_embedding,
        top_k=top_k,
        output_fields=["paper_id", "chunk_text", "section_title", "page_number"],
    )

    # Search visual summaries
    visual_collection = create_visual_summaries_collection()
    visual_results = search_vectors(
        visual_collection,
        query_embedding,
        top_k=top_k,
        output_fields=["paper_id", "figure_label", "caption", "summary", "diagram_type"],
    )

    # Collect all paper IDs for cross-referencing
    paper_ids = set()
    text_hits = []
    for hit in text_results:
        text_hits.append({
            "paper_id": hit.entity.get("paper_id"),
            "chunk_text": hit.entity.get("chunk_text"),
            "section_title": hit.entity.get("section_title"),
            "page_number": hit.entity.get("page_number"),
            "score": hit.score,
        })
        paper_ids.add(hit.entity.get("paper_id"))

    visual_hits = []
    for hit in visual_results:
        visual_hits.append({
            "paper_id": hit.entity.get("paper_id"),
            "figure_label": hit.entity.get("figure_label"),
            "caption": hit.entity.get("caption"),
            "summary": hit.entity.get("summary"),
            "diagram_type": hit.entity.get("diagram_type"),
            "score": hit.score,
        })
        paper_ids.add(hit.entity.get("paper_id"))

    logger.info(
        f"Retrieved {len(text_hits)} text chunks and "
        f"{len(visual_hits)} visual summaries from {len(paper_ids)} papers"
    )

    return {
        "text_results": text_hits,
        "visual_results": visual_hits,
        "all_paper_ids": list(paper_ids),
    }
