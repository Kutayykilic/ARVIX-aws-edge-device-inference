"""Seed a test image directly to the visual-assets Kafka topic for testing."""

import base64
import io
import sys
sys.path.insert(0, ".")

from PIL import Image, ImageDraw, ImageFont

from src.common.kafka_utils import create_producer, publish
from src.common.schemas import VisualAssetMessage
from src.common.logging_setup import setup_logging

logger = setup_logging("seed")


def create_test_diagram() -> str:
    """Create a simple architecture diagram as a test image."""
    img = Image.new("RGB", (800, 400), "white")
    draw = ImageDraw.Draw(img)

    # Draw boxes representing a neural network
    boxes = [
        (50, 150, 180, 250, "Input"),
        (230, 100, 360, 200, "Encoder"),
        (230, 220, 360, 320, "Attention"),
        (410, 150, 540, 250, "FFN"),
        (590, 150, 720, 250, "Output"),
    ]

    for x1, y1, x2, y2, label in boxes:
        draw.rectangle([x1, y1, x2, y2], outline="black", width=2)
        # Center text in box
        text_x = x1 + (x2 - x1) // 2 - len(label) * 3
        text_y = y1 + (y2 - y1) // 2 - 5
        draw.text((text_x, text_y), label, fill="black")

    # Draw arrows
    arrows = [(180, 200, 230, 150), (180, 200, 230, 270), (360, 150, 410, 200),
              (360, 270, 410, 200), (540, 200, 590, 200)]
    for x1, y1, x2, y2 in arrows:
        draw.line([(x1, y1), (x2, y2)], fill="black", width=2)

    draw.text((250, 30), "Transformer Architecture", fill="black")

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def main():
    logger.info("Creating test diagram...")
    image_b64 = create_test_diagram()

    msg = VisualAssetMessage(
        trace_id="seed-test-001",
        paper_id="test_seed_001",
        image_id="test_seed_001_fig_1",
        image_b64=image_b64,
        page_number=1,
        figure_label="Figure 1",
        caption="Transformer architecture with encoder, attention, and feed-forward layers",
        image_width=800,
        image_height=400,
        source_pdf_url="https://arxiv.org/pdf/test.pdf",
    )

    logger.info("Publishing test image to visual-assets topic...")
    producer = create_producer()
    publish(producer, "visual-assets", "test_seed_001_fig_1", msg)
    producer.close()

    logger.info("Test image published! The Vision Agent should pick it up.")
    logger.info("Check output/images/test_seed_001/ for the saved image and summary.")


if __name__ == "__main__":
    main()
