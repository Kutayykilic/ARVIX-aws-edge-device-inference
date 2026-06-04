#!/usr/bin/env python3
"""Direct text-chunk ingest for eval papers. Bypasses Kafka — reads PDFs from
disk, chunks, embeds, inserts into Milvus text_chunks collection. Used to
avoid waiting for the huge Kafka backlog to drain before eval runs."""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, ".")

from src.common.embeddings import embed_texts
from src.common.milvus_utils import create_text_chunks_collection, insert_text_chunks
from src.common.logging_setup import setup_logging
from src.data_eng_agent.chunking import chunk_text
from src.router_agent.pdf_parser import extract_text_blocks

logger = setup_logging("chunk_direct")


def main():
    papers_file = sys.argv[1] if len(sys.argv) > 1 else "data/eval_papers.txt"
    pdf_dir = Path("data/pdfs")

    with open(papers_file) as f:
        eval_ids = [line.strip() for line in f if line.strip()]
    logger.info(f"Processing {len(eval_ids)} papers")

    collection = create_text_chunks_collection()
    total = 0

    for i, pid in enumerate(eval_ids):
        safe = pid.replace("/", "_")
        pdf_path = pdf_dir / f"{safe}.pdf"
        if not pdf_path.exists() or pdf_path.stat().st_size < 1000:
            logger.warning(f"[{i+1}/{len(eval_ids)}] {pid}: PDF missing")
            continue

        try:
            with open(pdf_path, "rb") as fh:
                blocks = extract_text_blocks(fh.read())
        except Exception as e:
            logger.error(f"[{i+1}/{len(eval_ids)}] {pid}: parse failed: {e}")
            continue

        all_chunks = []
        for block in blocks:
            txt = block.get("text", "").strip()
            if len(txt) < 50:
                continue
            cs = chunk_text(
                text=txt,
                paper_id=pid,
                section_title=block.get("section_title", ""),
                page_number=block.get("page_number", 0),
                chunk_size=512,
                overlap=64,
            )
            all_chunks.extend(cs)

        if not all_chunks:
            logger.warning(f"[{i+1}/{len(eval_ids)}] {pid}: no chunks")
            continue

        embs = embed_texts([c["chunk_text"] for c in all_chunks])
        now = int(datetime.utcnow().timestamp())
        records = []
        for j, c in enumerate(all_chunks):
            records.append({
                "id": f"{pid}_direct_chunk_{j}"[:128],
                "paper_id": pid[:32],
                "chunk_text": c["chunk_text"][:4096],
                "section_title": c["section_title"][:256],
                "chunk_index": j,
                "embedding": embs[j],
                "page_number": c.get("page_number", 0),
                "created_at": now,
            })

        try:
            insert_text_chunks(collection, records)
            total += len(records)
            logger.info(f"[{i+1}/{len(eval_ids)}] {pid}: +{len(records)} chunks (total {total})")
        except Exception as e:
            logger.error(f"[{i+1}/{len(eval_ids)}] {pid}: insert failed: {e}")

    collection.flush()
    logger.info(f"DONE: {total} chunks from {len(eval_ids)} papers")


if __name__ == "__main__":
    main()
