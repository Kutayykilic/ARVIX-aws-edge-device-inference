"""Shared test fixtures."""

import os
import pytest

# Use localhost for tests (not Docker service names)
os.environ.setdefault("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")
os.environ.setdefault("MILVUS_HOST", "localhost")
os.environ.setdefault("MILVUS_PORT", "19530")
os.environ.setdefault("VISION_SERVER_URL", "http://localhost:8090")
os.environ.setdefault("OUTPUT_DIR", "./output/images")
os.environ.setdefault("LOG_DIR", "./logs")


@pytest.fixture
def sample_paper_data():
    return {
        "trace_id": "test-trace-001",
        "paper_id": "2301.12345",
        "title": "Attention Is All You Need: A Test Paper",
        "authors": ["Vaswani, A.", "Shazeer, N."],
        "abstract": "We propose a novel transformer architecture for sequence modeling.",
        "categories": ["cs.CV", "cs.AI"],
        "published_date": "2023-01-15T00:00:00Z",
        "pdf_url": "https://arxiv.org/pdf/2301.12345v1.pdf",
        "fetched_at": "2026-04-18T10:00:00Z",
    }


@pytest.fixture
def sample_visual_asset():
    """A minimal base64 PNG (1x1 red pixel)."""
    import base64
    # 1x1 red PNG
    png_bytes = (
        b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
        b'\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00'
        b'\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00'
        b'\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
    )
    return {
        "trace_id": "test-trace-001",
        "paper_id": "2301.12345",
        "image_id": "2301.12345_fig_1",
        "image_b64": base64.b64encode(png_bytes).decode("utf-8"),
        "page_number": 1,
        "figure_label": "Figure 1",
        "caption": "Architecture of the proposed transformer model",
        "image_width": 1,
        "image_height": 1,
        "source_pdf_url": "https://arxiv.org/pdf/2301.12345v1.pdf",
    }


@pytest.fixture
def sample_text_block():
    return {
        "trace_id": "test-trace-001",
        "paper_id": "2301.12345",
        "block_id": "2301.12345_sec_0",
        "text": (
            "We propose a novel architecture based on attention mechanisms. "
            "The transformer model replaces recurrent layers with multi-head "
            "self-attention, allowing for greater parallelization. Our approach "
            "achieves state-of-the-art results on machine translation benchmarks, "
            "demonstrating the effectiveness of the attention mechanism for "
            "sequence-to-sequence tasks without requiring recurrence or convolution."
        ),
        "section_title": "1. Introduction",
        "page_number": 1,
        "block_index": 0,
        "source_pdf_url": "https://arxiv.org/pdf/2301.12345v1.pdf",
    }
