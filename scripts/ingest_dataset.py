#!/usr/bin/env python3
"""Ingest locally-downloaded arXiv dataset into the pipeline via Kafka.

Reads metadata.jsonl and publishes papers to the raw-papers topic
so the Router Agent picks them up for PDF parsing.

Usage:
    python3 scripts/ingest_dataset.py --data-dir ./data --batch-size 50
"""

import argparse
import json
import sys
import time
import logging
from pathlib import Path

sys.path.insert(0, ".")

from src.common.kafka_utils import create_producer, publish
from src.common.schemas import RawPaperMessage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest dataset into pipeline")
    parser.add_argument("--data-dir", default="./data", help="Data directory with metadata.jsonl")
    parser.add_argument("--batch-size", type=int, default=50, help="Papers per batch")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between publishes (seconds)")
    parser.add_argument("--max-papers", type=int, default=0, help="Max papers to ingest (0=all)")
    parser.add_argument("--use-local-pdf", action="store_true",
                        help="Point pdf_url to local file instead of arXiv")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    metadata_file = data_dir / "metadata.jsonl"

    if not metadata_file.exists():
        logger.error(f"Metadata file not found: {metadata_file}")
        logger.error("Run bulk_download.py first!")
        sys.exit(1)

    # Load metadata
    papers = []
    with open(metadata_file) as f:
        for line in f:
            papers.append(json.loads(line))

    if args.max_papers > 0:
        papers = papers[:args.max_papers]

    logger.info(f"Loaded {len(papers)} papers from {metadata_file}")

    # If using local PDFs, verify they exist
    if args.use_local_pdf:
        pdf_dir = data_dir / "pdfs"
        available = []
        for p in papers:
            safe_name = p["paper_id"].replace("/", "_")
            pdf_path = pdf_dir / f"{safe_name}.pdf"
            if pdf_path.exists():
                p["pdf_url"] = f"file://{pdf_path.resolve()}"
                available.append(p)
        logger.info(f"{len(available)}/{len(papers)} have local PDFs")
        papers = available

    # Publish to Kafka
    producer = create_producer()
    published = 0

    for i, paper in enumerate(papers):
        msg = RawPaperMessage(
            paper_id=paper["paper_id"],
            title=paper.get("title", ""),
            authors=paper.get("authors", []),
            abstract=paper.get("abstract", ""),
            categories=paper.get("categories", "").split(),
            published_date=paper.get("published_date", ""),
            pdf_url=paper["pdf_url"],
        )

        publish(producer, "raw-papers", paper["paper_id"], msg)
        published += 1

        if published % args.batch_size == 0:
            logger.info(f"Published {published}/{len(papers)} papers to raw-papers topic")

        time.sleep(args.delay)

    producer.flush()
    producer.close()

    logger.info(f"Done! Published {published} papers to raw-papers topic.")
    logger.info("The Router Agent will now process them automatically.")


if __name__ == "__main__":
    main()
