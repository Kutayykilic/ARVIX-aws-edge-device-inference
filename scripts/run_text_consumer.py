#!/usr/bin/env python3
"""Simple text consumer: Kafka text-blocks → chunking → embedding → Milvus.

This is a lightweight alternative to the Spark-based Data Engineering Agent.
Same logic, no Spark overhead — good for single-node development/testing.
"""

import signal
import sys
import time
from datetime import datetime

sys.path.insert(0, ".")

from src.common.config import get_settings
from src.common.kafka_utils import create_consumer
from src.common.milvus_utils import create_text_chunks_collection, insert_text_chunks
from src.common.embeddings import embed_texts
from src.common.logging_setup import setup_logging
from src.data_eng_agent.chunking import chunk_text

logger = setup_logging("data_eng")

running = True


def handle_shutdown(signum, frame):
    global running
    logger.info("Shutdown signal received")
    running = False


def main():
    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    settings = get_settings()
    logger.info("=" * 60)
    logger.info("TEXT CONSUMER (chunking + embedding)")
    logger.info(f"  Topic: {settings.kafka.topic_text_blocks}")
    logger.info(f"  Milvus: {settings.milvus.host}:{settings.milvus.port}")
    logger.info("=" * 60)

    collection = create_text_chunks_collection()
    logger.info("Milvus text_chunks collection ready")

    consumer = create_consumer(
        topic=settings.kafka.topic_text_blocks,
        group_id="text-consumer-group",
    )

    BATCH_SIZE = 64
    pending_records = []
    processed = 0
    chunks_created = 0
    start_time = time.time()

    def flush():
        """Embed batched chunks and insert into Milvus."""
        nonlocal pending_records, chunks_created
        if not pending_records:
            return
        texts = [r["chunk_text"] for r in pending_records]
        embeddings = embed_texts(texts)
        now = int(datetime.utcnow().timestamp())
        milvus_records = []
        for i, chunk in enumerate(pending_records):
            milvus_records.append({
                "id": f"{chunk['paper_id']}_{chunk['block_id']}_{chunk['chunk_index']}"[:128],
                "paper_id": chunk["paper_id"][:32],
                "chunk_text": chunk["chunk_text"][:4096],
                "section_title": chunk["section_title"][:256],
                "chunk_index": chunk["chunk_index"],
                "embedding": embeddings[i],
                "page_number": chunk["page_number"],
                "created_at": now,
            })
        try:
            insert_text_chunks(collection, milvus_records)
            chunks_created += len(milvus_records)
        except Exception as e:
            logger.error(f"Milvus insert failed: {e}")
        pending_records = []

    while running:
        messages = consumer.poll(timeout_ms=2000)
        if not messages:
            # Flush any remaining and continue
            flush()
            # If queue seems drained, log and keep polling
            elapsed = time.time() - start_time
            if processed > 0:
                rate = processed / elapsed if elapsed > 0 else 0
                logger.info(
                    f"Idle — processed={processed} blocks, chunks={chunks_created}, "
                    f"rate={rate:.1f}/sec"
                )
            continue

        for topic_partition, records in messages.items():
            for record in records:
                data = record.value
                block_id = data.get("block_id", "unknown")
                text = data.get("text", "")

                chunks = chunk_text(
                    text=text,
                    paper_id=data.get("paper_id", ""),
                    section_title=data.get("section_title", ""),
                    page_number=data.get("page_number", 0),
                    chunk_size=512,
                    overlap=64,
                )
                for c in chunks:
                    c["block_id"] = block_id
                    pending_records.append(c)

                processed += 1

                if len(pending_records) >= BATCH_SIZE:
                    flush()

                if processed % 500 == 0:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"Processed {processed} blocks, {chunks_created} chunks "
                        f"in Milvus ({rate:.1f} blocks/sec)"
                    )

            consumer.commit()

    flush()
    logger.info(f"DONE: {processed} blocks → {chunks_created} chunks in Milvus")
    consumer.close()


if __name__ == "__main__":
    main()
