"""Tests for the Router Agent."""

import base64
import pytest
from unittest.mock import patch, MagicMock

from src.common.schemas import VisualAssetMessage, TextBlockMessage


class TestPdfParser:
    def test_extract_paper_id_from_caption(self):
        """Test caption association regex."""
        from src.router_agent.pdf_parser import associate_captions
        import re

        fig_pattern = re.compile(
            r"^(Fig(?:ure)?\.?\s*\d+[a-z]?)\s*[:\.]?\s*(.*)",
            re.IGNORECASE | re.DOTALL,
        )

        # Test various caption formats
        assert fig_pattern.match("Figure 1: Architecture overview")
        assert fig_pattern.match("Fig. 2. Results comparison")
        assert fig_pattern.match("Figure 3a: Detail view")
        assert not fig_pattern.match("The figure shows results")

    def test_associate_captions_with_images(self):
        from src.router_agent.pdf_parser import associate_captions

        images = [
            {"page_number": 1, "image_b64": "abc", "image_width": 200, "image_height": 200},
            {"page_number": 2, "image_b64": "def", "image_width": 300, "image_height": 300},
        ]
        text_blocks = [
            {"text": "Figure 1: Architecture diagram", "page_number": 1, "block_index": 0},
            {"text": "Some random text", "page_number": 1, "block_index": 1},
            {"text": "Figure 2: Results table", "page_number": 2, "block_index": 2},
        ]

        results = associate_captions(images, text_blocks)

        assert len(results) == 2
        # First image should match "Figure 1"
        _, label1, caption1 = results[0]
        assert "Figure 1" in label1
        assert "Architecture" in caption1

        # Second image should match "Figure 2"
        _, label2, caption2 = results[1]
        assert "Figure 2" in label2

    def test_associate_captions_no_match(self):
        """Images without matching captions get auto-numbered labels."""
        from src.router_agent.pdf_parser import associate_captions

        images = [
            {"page_number": 3, "image_b64": "abc", "image_width": 200, "image_height": 200},
        ]
        text_blocks = [
            {"text": "No figure reference here", "page_number": 3, "block_index": 0},
        ]

        results = associate_captions(images, text_blocks)
        assert len(results) == 1
        _, label, caption = results[0]
        assert "Figure" in label
        assert caption == ""


class TestSchemas:
    def test_visual_asset_message(self, sample_visual_asset):
        msg = VisualAssetMessage(**sample_visual_asset)
        assert msg.image_id == "2301.12345_fig_1"
        assert msg.paper_id == "2301.12345"
        assert len(msg.image_b64) > 0

    def test_text_block_message(self, sample_text_block):
        msg = TextBlockMessage(**sample_text_block)
        assert msg.paper_id == "2301.12345"
        assert msg.section_title == "1. Introduction"
        assert len(msg.text) > 100
