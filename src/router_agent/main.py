"""Router Agent: Parse PDFs, extract images and text, route to Kafka topics."""

import signal
from pathlib import Path

from src.common.config import get_settings
from src.common.kafka_utils import create_consumer, create_producer, publish
from src.common.logging_setup import setup_logging
from src.common.schemas import (
    RawPaperMessage,
    VisualAssetMessage,
    TextBlockMessage,
)
from src.router_agent.pdf_parser import (
    download_pdf,
    extract_images,
    extract_text_blocks,
    associate_captions,
)
from src.vision_agent.image_processing import save_image_to_disk

logger = setup_logging("router")

running = True


def handle_shutdown(signum, frame):
    global running
    logger.info("Shutdown signal received")
    running = False


def process_paper(msg_data: dict, producer) -> bool:
    """Process a single paper: download PDF, extract assets, route to topics."""
    try:
        paper = RawPaperMessage(**msg_data)
        settings = get_settings()

        logger.info(
            f"[{paper.trace_id}] Processing paper: {paper.paper_id} - "
            f"{paper.title[:60]}..."
        )

        # Step 1: Download PDF
        pdf_bytes = download_pdf(paper.pdf_url)
        logger.info(f"[{paper.trace_id}] Step 1/4: PDF downloaded ({len(pdf_bytes)} bytes)")

        # Step 2: Extract images
        raw_images = extract_images(pdf_bytes)
        logger.info(f"[{paper.trace_id}] Step 2/4: Extracted {len(raw_images)} images")

        # Step 3: Extract text blocks
        text_blocks = extract_text_blocks(pdf_bytes)
        logger.info(f"[{paper.trace_id}] Step 3/4: Extracted {len(text_blocks)} text blocks")

        # Step 4a: Associate captions with images and route to visual-assets
        captioned_images = associate_captions(raw_images, text_blocks)
        for idx, (img, figure_label, caption) in enumerate(captioned_images):
            image_id = f"{paper.paper_id}_fig_{idx + 1}"

            # Save image to disk for debugging
            save_image_to_disk(
                img["image_b64"], paper.paper_id, image_id
            )

            asset_msg = VisualAssetMessage(
                trace_id=paper.trace_id,
                paper_id=paper.paper_id,
                image_id=image_id,
                image_b64=img["image_b64"],
                page_number=img["page_number"],
                figure_label=figure_label,
                caption=caption,
                image_width=img["image_width"],
                image_height=img["image_height"],
                source_pdf_url=paper.pdf_url,
            )
            publish(
                producer,
                topic=settings.kafka.topic_visual_assets,
                key=image_id,
                value=asset_msg,
            )

        # Step 4b: Route text blocks to text-blocks topic
        for block in text_blocks:
            block_id = f"{paper.paper_id}_sec_{block['block_index']}"
            text_msg = TextBlockMessage(
                trace_id=paper.trace_id,
                paper_id=paper.paper_id,
                block_id=block_id,
                text=block["text"],
                section_title=block["section_title"],
                page_number=block["page_number"],
                block_index=block["block_index"],
                source_pdf_url=paper.pdf_url,
            )
            publish(
                producer,
                topic=settings.kafka.topic_text_blocks,
                key=block_id,
                value=text_msg,
            )

        logger.info(
            f"[{paper.trace_id}] Step 4/4: Routed {len(captioned_images)} images "
            f"and {len(text_blocks)} text blocks"
        )
        logger.info(
            f"[{paper.trace_id}] DONE: Paper {paper.paper_id} fully routed"
        )
        return True

    except Exception as e:
        trace_id = msg_data.get("trace_id", "unknown")
        logger.error(f"[{trace_id}] Failed to process paper: {e}", exc_info=True)
        return False


def main():
    global running
    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    settings = get_settings()
    settings.output.ensure_dirs()

    logger.info("=" * 60)
    logger.info("ROUTER AGENT starting up")
    logger.info(f"  Kafka: {settings.kafka.bootstrap_servers}")
    logger.info(f"  Input topic: {settings.kafka.topic_raw_papers}")
    logger.info(f"  Output topics: {settings.kafka.topic_visual_assets}, "
                f"{settings.kafka.topic_text_blocks}")
    logger.info(f"  Images saved to: {settings.output.images_dir}")
    logger.info("=" * 60)

    consumer = create_consumer(
        topic=settings.kafka.topic_raw_papers,
        group_id="router-agent-group",
    )
    producer = create_producer()

    logger.info("Waiting for papers to process...")

    processed = 0
    failed = 0

    while running:
        messages = consumer.poll(timeout_ms=1000)
        for topic_partition, records in messages.items():
            for record in records:
                success = process_paper(record.value, producer)
                if success:
                    processed += 1
                else:
                    failed += 1
                consumer.commit()
                logger.info(f"Stats: processed={processed}, failed={failed}")

    consumer.close()
    producer.close()
    logger.info(f"Router Agent shut down. Total: processed={processed}, failed={failed}")


if __name__ == "__main__":
    main()
