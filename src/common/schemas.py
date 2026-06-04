"""Pydantic models for Kafka message schemas."""

import uuid
from datetime import datetime
from pydantic import BaseModel, Field


def generate_trace_id() -> str:
    return str(uuid.uuid4())


class RawPaperMessage(BaseModel):
    """Kafka message for raw-papers topic."""
    trace_id: str = Field(default_factory=generate_trace_id)
    paper_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published_date: str
    pdf_url: str
    fetched_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class VisualAssetMessage(BaseModel):
    """Kafka message for visual-assets topic."""
    trace_id: str
    paper_id: str
    image_id: str
    image_b64: str
    page_number: int
    figure_label: str
    caption: str = ""
    image_width: int = 0
    image_height: int = 0
    source_pdf_url: str = ""


class TextBlockMessage(BaseModel):
    """Kafka message for text-blocks topic."""
    trace_id: str
    paper_id: str
    block_id: str
    text: str
    section_title: str = ""
    page_number: int = 0
    block_index: int = 0
    source_pdf_url: str = ""


class VisualSummaryRecord(BaseModel):
    """Record stored in Milvus visual_summaries collection."""
    id: str  # = image_id
    paper_id: str
    figure_label: str
    caption: str
    summary: str
    diagram_type: str
    embedding: list[float]
    page_number: int = 0
    created_at: int = Field(default_factory=lambda: int(datetime.utcnow().timestamp()))


class TextChunkRecord(BaseModel):
    """Record stored in Milvus text_chunks collection."""
    id: str  # = {paper_id}_chunk_{N}
    paper_id: str
    chunk_text: str
    section_title: str
    chunk_index: int
    embedding: list[float]
    page_number: int = 0
    created_at: int = Field(default_factory=lambda: int(datetime.utcnow().timestamp()))


class QueryRequest(BaseModel):
    """User query to the Auditor Agent."""
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    """Response from the Auditor Agent."""
    answer: str
    sources: list[dict]
    evaluation: dict
    warnings: list[str] = []
