"""Vision Agent: Kafka consumer → Pixtral inference → Milvus storage.

This is the centerpiece of the pipeline. It:
1. Consumes images from the 'visual-assets' Kafka topic
2. Saves each image to disk for debugging
3. Sends the image to Pixtral-12B for analysis
4. Embeds the summary text with sentence-transformers
5. Stores the summary + embedding in Milvus
6. Writes a JSON sidecar file next to the image with the VLM output
"""

import signal
import sys

from src.common.config import get_settings
from src.common.kafka_utils import create_consumer, create_producer, publish
from src.common.milvus_utils import (
    create_visual_summaries_collection,
    insert_visual_summary,
)
from src.common.embeddings import embed_text
from src.common.logging_setup import setup_logging
from src.common.schemas import VisualAssetMessage, VisualSummaryRecord, TextBlockMessage
from src.vision_agent.llm_client import analyze_image
from src.vision_agent.image_processing import (
    resize_image_b64,
    save_image_to_disk,
    save_summary_sidecar,
)

logger = setup_logging("vision")

running = True


def handle_shutdown(signum, frame):
    global running
    logger.info("Shutdown signal received, finishing current message...")
    running = False


def process_message(msg_data: dict, collection, text_producer) -> bool:
    """Process a single visual asset message. Returns True on success."""
    try:
        asset = VisualAssetMessage(**msg_data)
        logger.info(
            f"[{asset.trace_id}] Processing image {asset.image_id} "
            f"from paper {asset.paper_id}"
        )

        settings = get_settings()

        # Step 1: Save raw image to disk for debugging
        save_image_to_disk(
            asset.image_b64, asset.paper_id, asset.image_id
        )
        logger.info(f"[{asset.trace_id}] Step 1/5: Image saved to disk")

        # Step 2: Resize if needed
        processed_b64 = resize_image_b64(
            asset.image_b64, settings.vision.max_image_size
        )
        logger.info(f"[{asset.trace_id}] Step 2/5: Image preprocessed")

        # Step 3: Call Pixtral for analysis
        analysis = analyze_image(
            processed_b64, caption=asset.caption, settings=settings.vision
        )
        logger.info(
            f"[{asset.trace_id}] Step 3/5: Pixtral analysis complete "
            f"(type={analysis['diagram_type']}, {analysis['inference_time_seconds']}s)"
        )

        # Step 4: Embed the summary text
        embedding = embed_text(analysis["summary"])
        logger.info(f"[{asset.trace_id}] Step 4/5: Summary embedded (dim={len(embedding)})")

        # Step 5a: Store in Milvus (truncate fields to fit Milvus schema limits)
        record = VisualSummaryRecord(
            id=asset.image_id,
            paper_id=asset.paper_id,
            figure_label=asset.figure_label[:64],
            caption=asset.caption[:2048],
            summary=analysis["summary"][:8192],
            diagram_type=analysis["diagram_type"],
            embedding=embedding,
            page_number=asset.page_number,
        )
        insert_visual_summary(collection, record.model_dump())
        logger.info(f"[{asset.trace_id}] Step 5/5: Stored in Milvus")

        # Step 5b: Write sidecar JSON for debugging
        save_summary_sidecar(
            paper_id=asset.paper_id,
            image_id=asset.image_id,
            figure_label=asset.figure_label,
            caption=asset.caption,
            vlm_summary=analysis["summary"],
            diagram_type=analysis["diagram_type"],
            model_used=settings.vision.model_name,
            inference_time=analysis["inference_time_seconds"],
            trace_id=asset.trace_id,
        )

        # Step 6: Feed the image summary back into the text pipeline so it becomes
        # part of the unified searchable corpus (not just visual_summaries)
        combined_text = (
            f"[{asset.figure_label} - {analysis['diagram_type']}] "
            f"Caption: {asset.caption}\n"
            f"Visual summary: {analysis['summary']}"
        )
        text_msg = TextBlockMessage(
            trace_id=asset.trace_id,
            paper_id=asset.paper_id,
            block_id=f"{asset.image_id}_vlm_summary",
            text=combined_text,
            section_title=f"{asset.figure_label} (visual summary)",
            page_number=asset.page_number,
            block_index=0,
            source_pdf_url=asset.source_pdf_url,
        )
        publish(
            text_producer,
            topic=settings.kafka.topic_text_blocks,
            key=text_msg.block_id,
            value=text_msg,
        )
        logger.info(f"[{asset.trace_id}] Step 6/6: VLM summary merged into text pipeline")

        logger.info(
            f"[{asset.trace_id}] DONE: {asset.image_id} fully processed "
            f"({analysis['inference_time_seconds']}s inference)"
        )
        return True

    except Exception as e:
        trace_id = msg_data.get("trace_id", "unknown")
        logger.error(f"[{trace_id}] Failed to process message: {e}", exc_info=True)
        return False


def main():
    global running
    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    settings = get_settings()
    settings.output.ensure_dirs()

    logger.info("=" * 60)
    logger.info("VISION AGENT starting up")
    logger.info(f"  Kafka: {settings.kafka.bootstrap_servers}")
    logger.info(f"  Topic: {settings.kafka.topic_visual_assets}")
    logger.info(f"  Vision server: {settings.vision.server_url}")
    logger.info(f"  Output dir: {settings.output.images_dir}")
    logger.info("=" * 60)

    # Connect to Milvus and ensure collection exists
    collection = create_visual_summaries_collection()
    logger.info("Milvus collection ready")

    # Create Kafka consumer + producer (producer feeds summaries back to text-blocks)
    consumer = create_consumer(
        topic=settings.kafka.topic_visual_assets,
        group_id="vision-agent-group",
    )
    text_producer = create_producer()
    logger.info("Text producer ready (will merge VLM summaries into text pipeline)")

    logger.info("Waiting for visual assets...")

    processed = 0
    failed = 0

    while running:
        messages = consumer.poll(timeout_ms=1000)
        for topic_partition, records in messages.items():
            for record in records:
                success = process_message(record.value, collection, text_producer)
                if success:
                    processed += 1
                    # Only commit on success — failed messages get retried
                    consumer.commit()
                else:
                    failed += 1
                    # Still commit to avoid infinite retry on permanently broken messages
                    consumer.commit()

                logger.info(f"Stats: processed={processed}, failed={failed}")

    consumer.close()
    text_producer.close()
    logger.info(f"Vision Agent shut down. Total: processed={processed}, failed={failed}")


if __name__ == "__main__":
    main()
