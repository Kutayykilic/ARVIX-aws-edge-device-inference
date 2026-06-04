#!/usr/bin/env python3
"""Replay all image sidecar JSONs into the visual_summaries Milvus collection.

Used to rebuild visual_summaries after a Milvus wipe. The sidecar JSONs in
output/images/ are the source of truth — they were written as each image was
processed by the vision agent.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, ".")

from src.common.embeddings import embed_texts
from src.common.milvus_utils import create_visual_summaries_collection
from src.common.logging_setup import setup_logging

logger = setup_logging("replay")


def main():
    sidecars = sorted(Path("output/images").rglob("*_summary.json"))
    logger.info(f"Found {len(sidecars)} sidecar files")

    collection = create_visual_summaries_collection()
    logger.info("Milvus collection ready")

    BATCH = 64
    batch_texts = []
    batch_records = []
    total = 0

    def flush():
        nonlocal batch_texts, batch_records, total
        if not batch_records:
            return
        embeddings = embed_texts(batch_texts)
        now = int(datetime.utcnow().timestamp())
        # Re-build rows with the embedding vector now that we have it.
        for i, row in enumerate(batch_records):
            row["embedding"] = embeddings[i]
            row["created_at"] = now
        # Columnar insert matching the schema order.
        collection.insert([
            [r["id"] for r in batch_records],
            [r["paper_id"] for r in batch_records],
            [r["figure_label"] for r in batch_records],
            [r["caption"] for r in batch_records],
            [r["summary"] for r in batch_records],
            [r["diagram_type"] for r in batch_records],
            [r["embedding"] for r in batch_records],
            [r["page_number"] for r in batch_records],
            [r["created_at"] for r in batch_records],
        ])
        total += len(batch_records)
        logger.info(f"Inserted batch of {len(batch_records)}, total={total}")
        batch_texts = []
        batch_records = []

    for sc in sidecars:
        try:
            data = json.loads(sc.read_text())
        except Exception as e:
            logger.error(f"Failed to parse {sc}: {e}")
            continue

        summary = data.get("vlm_summary", "") or ""
        caption = data.get("original_caption", "") or ""
        # Embed text = summary (falls back to caption if empty).
        embed_src = summary if summary.strip() else caption
        if not embed_src.strip():
            continue

        record = {
            "id": data["image_id"][:64],
            "paper_id": data["paper_id"][:32],
            "figure_label": (data.get("figure_label") or "")[:64],
            "caption": caption[:2048],
            "summary": summary[:8192],
            "diagram_type": (data.get("diagram_type") or "other")[:64],
            "page_number": 0,
        }
        batch_texts.append(embed_src)
        batch_records.append(record)

        if len(batch_records) >= BATCH:
            flush()

    flush()
    collection.flush()
    logger.info(f"Done. Inserted {total} visual summaries into Milvus")
    logger.info(f"Collection entities: {collection.num_entities}")


if __name__ == "__main__":
    main()
