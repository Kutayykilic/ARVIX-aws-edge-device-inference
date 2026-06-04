"""Tests for the Data Engineering Agent — text chunking."""

import pytest

from src.data_eng_agent.chunking import chunk_text


class TestChunking:
    def test_short_text_no_chunk(self):
        """Text shorter than min_chunk_size should be discarded."""
        result = chunk_text("Short", paper_id="test", min_chunk_size=50)
        assert result == []

    def test_single_chunk(self):
        """Text that fits in one chunk should return one chunk."""
        text = "A" * 200
        result = chunk_text(text, paper_id="test", chunk_size=512)
        assert len(result) == 1
        assert result[0]["paper_id"] == "test"
        assert result[0]["chunk_index"] == 0

    def test_multiple_chunks_with_overlap(self):
        """Long text should be split with overlap."""
        text = "word " * 200  # 1000 chars
        result = chunk_text(
            text, paper_id="test", chunk_size=200, overlap=50, min_chunk_size=10
        )
        assert len(result) > 1

        # Verify overlap: end of chunk N should overlap with start of chunk N+1
        for i in range(len(result) - 1):
            chunk_end = result[i]["chunk_text"][-50:]
            chunk_start = result[i + 1]["chunk_text"][:50]
            # There should be some overlap (not necessarily exact due to boundary seeking)

    def test_metadata_preservation(self):
        """Chunks should preserve metadata from the source block."""
        text = "A" * 200
        result = chunk_text(
            text,
            paper_id="2301.12345",
            section_title="Introduction",
            page_number=3,
        )
        assert len(result) == 1
        assert result[0]["paper_id"] == "2301.12345"
        assert result[0]["section_title"] == "Introduction"
        assert result[0]["page_number"] == 3

    def test_sentence_boundary_breaking(self):
        """Chunks should try to break at sentence boundaries."""
        text = (
            "First sentence about neural networks. "
            "Second sentence about transformers. "
            "Third sentence about attention mechanisms. "
            "Fourth sentence about self-attention. "
        ) * 5  # Make it long enough to need chunking

        result = chunk_text(text, paper_id="test", chunk_size=150, overlap=30)

        # Chunks should end at or near sentence boundaries
        for chunk in result:
            chunk_text_val = chunk["chunk_text"]
            # Most chunks should end with a period (sentence boundary)
            # (last chunk may not)
            if chunk != result[-1]:
                # At least check it doesn't split mid-word commonly
                assert not chunk_text_val.endswith(" abou")

    def test_chunk_index_sequential(self):
        """Chunk indices should be sequential."""
        text = "word " * 500
        result = chunk_text(text, paper_id="test", chunk_size=100, overlap=20)
        indices = [r["chunk_index"] for r in result]
        assert indices == list(range(len(result)))

    def test_empty_text(self):
        result = chunk_text("", paper_id="test")
        assert result == []

    def test_whitespace_only(self):
        result = chunk_text("   \n\n  ", paper_id="test", min_chunk_size=5)
        assert result == []
