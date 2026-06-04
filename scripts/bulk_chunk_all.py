#!/usr/bin/env python3
"""Bulk-chunk all PDFs into Milvus text_chunks. Split-aware for parallelism.

Usage:
    # Process papers at metadata indices [start, end)
    python scripts/bulk_chunk_all.py --start 0 --end 10000

Run 3 in parallel for ~3x speedup.

Idempotent-ish: uses a bulk-prefix ID so it won't clobber live-pipeline data.
Prints per-100-paper progress to stdout.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, ".")

from src.common.embeddings import embed_texts
from src.common.milvus_utils import create_text_chunks_collection
from src.common.logging_setup import setup_logging
from src.data_eng_agent.chunking import chunk_text
from src.router_agent.pdf_parser import extract_text_blocks


def insert_no_flush(collection, records):
    """Insert without flushing. Caller flushes periodically."""
    if not records:
        return
    collection.insert([
        [r["id"] for r in records],
        [r["paper_id"] for r in records],
        [r["chunk_text"] for r in records],
        [r["section_title"] for r in records],
        [r["chunk_index"] for r in records],
        [r["embedding"] for r in records],
        [r["page_number"] for r in records],
        [r["created_at"] for r in records],
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=30000)
    ap.add_argument("--worker-id", type=str, default="w0")
    args = ap.parse_args()

    logger = setup_logging(f"bulk_{args.worker_id}")
    logger.info(f"Worker {args.worker_id}: papers [{args.start}, {args.end})")

    # Load metadata slice
    metas = []
    with open("data/metadata.jsonl") as f:
        for i, line in enumerate(f):
            if args.start <= i < args.end:
                metas.append(json.loads(line))
            if i >= args.end:
                break

    pdf_dir = Path("data/pdfs")
    viable = []
    for m in metas:
        safe = m["paper_id"].replace("/", "_")
        p = pdf_dir / f"{safe}.pdf"
        if p.exists() and p.stat().st_size > 5_000:
            viable.append((m, p))
    logger.info(f"{len(viable)}/{len(metas)} papers have PDFs")

    collection = create_text_chunks_collection()

    processed = 0
    total_chunks = 0
    start_time = time.time()
    last_log = start_time
    pending_buffer = []   # accumulate chunks across papers
    BUFFER_SIZE = 1000    # flush after this many chunks
    FLUSH_EVERY_PAPERS = 200  # Milvus flush cadence

    def emit(buffer, force_flush=False):
        nonlocal pending_buffer, total_chunks
        if not buffer:
            return
        try:
            insert_no_flush(collection, buffer)
            total_chunks += len(buffer)
        except Exception as e:
            logger.error(f"insert failed: {e}")
        pending_buffer = []
        if force_flush:
            try:
                collection.flush()
            except Exception as e:
                logger.warning(f"flush failed: {e}")

    for m, pdf_path in viable:
        pid = m["paper_id"]

        try:
            with open(pdf_path, "rb") as fh:
                blocks = extract_text_blocks(fh.read())
        except Exception as e:
            logger.warning(f"parse failed {pid}: {e}")
            processed += 1
            continue

        all_chunks = []
        for b in blocks:
            t = b.get("text", "").strip()
            if len(t) < 50:
                continue
            cs = chunk_text(
                text=t, paper_id=pid,
                section_title=b.get("section_title", ""),
                page_number=b.get("page_number", 0),
                chunk_size=512, overlap=64,
            )
            all_chunks.extend(cs)

        if all_chunks:
            try:
                embs = embed_texts([c["chunk_text"] for c in all_chunks])
                now = int(datetime.utcnow().timestamp())
                for j, c in enumerate(all_chunks):
                    pending_buffer.append({
                        "id": f"b_{pid}_{j}"[:128],
                        "paper_id": pid[:32],
                        "chunk_text": c["chunk_text"][:4096],
                        "section_title": c["section_title"][:256],
                        "chunk_index": j,
                        "embedding": embs[j],
                        "page_number": c.get("page_number", 0),
                        "created_at": now,
                    })
            except Exception as e:
                logger.error(f"embed failed {pid}: {e}")

        processed += 1

        if len(pending_buffer) >= BUFFER_SIZE:
            emit(pending_buffer)

        if processed % FLUSH_EVERY_PAPERS == 0:
            emit(pending_buffer, force_flush=True)

        now = time.time()
        if now - last_log > 30:
            elapsed = now - start_time
            rate = processed / elapsed if elapsed > 0 else 0
            remaining = len(viable) - processed
            eta_min = remaining / rate / 60 if rate > 0 else -1
            logger.info(
                f"[{args.worker_id}] {processed}/{len(viable)} papers, "
                f"{total_chunks} chunks (+{len(pending_buffer)} pending) "
                f"({rate:.2f} pap/s, ETA {eta_min:.0f} min)"
            )
            last_log = now

    emit(pending_buffer, force_flush=True)
    logger.info(
        f"[{args.worker_id}] DONE: {processed} papers, {total_chunks} chunks, "
        f"{(time.time() - start_time)/60:.1f} min"
    )


if __name__ == "__main__":
    main()
