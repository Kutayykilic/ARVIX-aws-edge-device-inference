"""Text chunking with overlap for semantic preservation."""

import logging

logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    paper_id: str,
    section_title: str = "",
    page_number: int = 0,
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_size: int = 50,
) -> list[dict]:
    """Split text into overlapping chunks.

    Args:
        text: The text to chunk
        paper_id: arXiv paper ID for metadata
        section_title: Section header for metadata
        page_number: Source page number
        chunk_size: Target chunk size in characters
        overlap: Number of overlapping characters between chunks
        min_chunk_size: Minimum chunk size (discard smaller fragments)

    Returns:
        List of chunk dicts with keys: chunk_text, paper_id, section_title,
        chunk_index, page_number
    """
    text = text.strip()
    if len(text) < min_chunk_size:
        return []

    # If text fits in one chunk, return as-is
    if len(text) <= chunk_size:
        return [{
            "chunk_text": text.strip(),
            "paper_id": paper_id,
            "section_title": section_title,
            "page_number": page_number,
            "chunk_index": 0,
        }]

    chunks = []
    start = 0
    chunk_idx = 0

    while start < len(text):
        end = start + chunk_size

        # Try to break at a sentence boundary
        if end < len(text):
            # Look for period, question mark, or newline near the end
            for boundary_char in [". ", "? ", "! ", "\n"]:
                boundary = text.rfind(boundary_char, start + chunk_size // 2, end)
                if boundary != -1:
                    end = boundary + 1
                    break

        chunk_text = text[start:end].strip()

        if len(chunk_text) >= min_chunk_size:
            chunks.append({
                "chunk_text": chunk_text,
                "paper_id": paper_id,
                "section_title": section_title,
                "page_number": page_number,
                "chunk_index": chunk_idx,
            })
            chunk_idx += 1

        # Move start forward, accounting for overlap
        start = end - overlap
        if start >= len(text):
            break

    logger.debug(f"Chunked text into {len(chunks)} chunks (paper={paper_id})")
    return chunks
