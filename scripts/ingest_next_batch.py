#!/usr/bin/env python3
"""Ingest the next N unprocessed papers and track which ones were used."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from src.common.kafka_utils import create_producer, publish
from src.common.schemas import RawPaperMessage
from src.common.logging_setup import setup_logging

logger = setup_logging("ingest")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--skip", type=int, default=0, help="Skip first N papers")
    parser.add_argument("--count", type=int, default=1000, help="How many new papers to ingest")
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    metadata_file = data_dir / "metadata.jsonl"
    pdf_dir = data_dir / "pdfs"

    # Load all metadata
    all_papers = []
    with open(metadata_file) as f:
        for line in f:
            all_papers.append(json.loads(line))
    logger.info(f"Loaded {len(all_papers)} total papers from metadata")

    # Filter to those with local PDFs
    with_pdfs = []
    for p in all_papers:
        safe_name = p["paper_id"].replace("/", "_")
        pdf_path = pdf_dir / f"{safe_name}.pdf"
        if pdf_path.exists() and pdf_path.stat().st_size > 1000:
            p["pdf_url"] = f"file://{pdf_path.resolve()}"
            with_pdfs.append(p)
    logger.info(f"{len(with_pdfs)} have local PDFs")

    # Select batch: skip first N, take next M
    batch = with_pdfs[args.skip : args.skip + args.count]
    logger.info(f"Selected batch: papers {args.skip}..{args.skip + len(batch)} "
                f"({len(batch)} papers)")

    # Save manifest of what we're ingesting
    manifest_path = data_dir / f"ingest_manifest_{args.skip}_{args.skip + args.count}.jsonl"
    with open(manifest_path, "w") as f:
        for p in batch:
            f.write(json.dumps({
                "paper_id": p["paper_id"],
                "title": p.get("title", ""),
                "categories": p.get("categories", ""),
            }) + "\n")
    logger.info(f"Manifest saved: {manifest_path}")

    # Publish to Kafka
    producer = create_producer()
    for i, paper in enumerate(batch):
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
        if (i + 1) % 100 == 0:
            logger.info(f"Published {i+1}/{len(batch)}")
        time.sleep(args.delay)

    producer.flush()
    producer.close()
    logger.info(f"Done. Published {len(batch)} papers. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
