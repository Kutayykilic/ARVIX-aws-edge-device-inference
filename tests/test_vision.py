"""Tests for the Vision Agent."""

import base64
import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.common.schemas import VisualAssetMessage, VisualSummaryRecord
from src.vision_agent.image_processing import (
    save_image_to_disk,
    save_summary_sidecar,
    resize_image_b64,
)


def _make_test_png_b64(width=100, height=100):
    """Create a test PNG image as base64."""
    from PIL import Image
    import io

    img = Image.new("RGB", (width, height), color="red")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


class TestImageProcessing:
    def test_save_image_to_disk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_b64 = _make_test_png_b64()
            path = save_image_to_disk(
                img_b64, "test_paper", "test_paper_fig_1", output_dir=tmpdir
            )
            assert path.exists()
            assert path.name == "fig_1.png"
            assert path.parent.name == "test_paper"

    def test_save_summary_sidecar(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_summary_sidecar(
                paper_id="test_paper",
                image_id="test_paper_fig_1",
                figure_label="Figure 1",
                caption="Test caption",
                vlm_summary="This shows a transformer architecture with...",
                diagram_type="architecture",
                model_used="pixtral-12b-Q4_K_M",
                inference_time=8.3,
                trace_id="test-trace",
                output_dir=tmpdir,
            )
            assert path.exists()
            assert path.name == "fig_1_summary.json"

            # Verify JSON content
            data = json.loads(path.read_text())
            assert data["image_id"] == "test_paper_fig_1"
            assert data["vlm_summary"] == "This shows a transformer architecture with..."
            assert data["diagram_type"] == "architecture"
            assert data["inference_time_seconds"] == 8.3
            assert data["trace_id"] == "test-trace"
            assert data["image_file"] == "fig_1.png"

    def test_resize_small_image(self):
        """Small images should not be resized."""
        img_b64 = _make_test_png_b64(50, 50)
        result = resize_image_b64(img_b64, max_size=1024)
        assert result == img_b64

    def test_resize_large_image(self):
        """Large images should be resized."""
        img_b64 = _make_test_png_b64(2000, 1500)
        result = resize_image_b64(img_b64, max_size=1024)
        assert result != img_b64

        # Verify the resized image is smaller
        from PIL import Image
        import io
        resized_data = base64.b64decode(result)
        img = Image.open(io.BytesIO(resized_data))
        assert max(img.size) <= 1024


class TestLlmClient:
    @patch("src.vision_agent.llm_client.requests.post")
    def test_analyze_image(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{
                "message": {
                    "content": (
                        "DIAGRAM_TYPE: architecture\n"
                        "SUMMARY: This diagram shows a multi-layer transformer "
                        "architecture with self-attention and feed-forward layers."
                    )
                }
            }]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        from src.vision_agent.llm_client import analyze_image
        from src.common.config import VisionSettings
        settings = VisionSettings(server_url="http://localhost:8090")

        result = analyze_image(
            _make_test_png_b64(),
            caption="Test caption",
            settings=settings,
        )

        assert result["diagram_type"] == "architecture"
        assert "transformer" in result["summary"].lower()
        assert "inference_time_seconds" in result
        mock_post.assert_called_once()

    @patch("src.vision_agent.llm_client.requests.post")
    def test_analyze_image_unstructured_response(self, mock_post):
        """Handle responses that don't follow the structured format."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{
                "message": {
                    "content": "This is a neural network diagram showing conv layers."
                }
            }]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        from src.vision_agent.llm_client import analyze_image
        from src.common.config import VisionSettings
        settings = VisionSettings(server_url="http://localhost:8090")

        result = analyze_image(_make_test_png_b64(), settings=settings)

        assert result["diagram_type"] == "other"
        assert "neural network" in result["summary"].lower()


class TestVisualSummaryRecord:
    def test_create_record(self):
        record = VisualSummaryRecord(
            id="test_fig_1",
            paper_id="2301.12345",
            figure_label="Figure 1",
            caption="Test",
            summary="A transformer architecture",
            diagram_type="architecture",
            embedding=[0.1] * 384,
            page_number=1,
        )
        assert record.id == "test_fig_1"
        assert len(record.embedding) == 384
        assert record.created_at > 0
