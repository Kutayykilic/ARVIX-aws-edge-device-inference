#!/usr/bin/env python3
"""Import Parquet shards (text_chunks vectors from AWS run) into local Milvus.

Usage:
    python scripts/import_from_parquet.py --src s3://kutay97-rag-pdfs-2026/parquet/
    python scripts/import_from_parquet.py --src /tmp/parquet/

Either an S3 prefix (auto-downloads) or a local dir of .parquet shards.
Each shard must have columns: id, paper_id, chunk_text, section_title,
chunk_index, embedding, page_number, created_at.
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, ".")

import pyarrow.parquet as pq

from src.common.milvus_utils import create_text_chunks_collection
from src.common.logging_setup import setup_logging

logger = setup_logging("parquet_import")
BATCH = 1000


def maybe_download(src: str) -> Path:
    if src.startswith("s3://"):
        d = Path(tempfile.mkdtemp(prefix="parquet_"))
        logger.info(f"Downloading {src} → {d}")
        subprocess.check_call(
            ["aws", "s3", "sync", src, str(d), "--quiet", "--no-progress"]
        )
        return d
    return Path(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="s3:// prefix or local dir")
    args = ap.parse_args()

    src_dir = maybe_download(args.src)
    shards = sorted(src_dir.glob("*.parquet"))
    if not shards:
        sys.exit(f"No .parquet files in {src_dir}")
    logger.info(f"Found {len(shards)} parquet shards")

    coll = create_text_chunks_collection()
    total = 0
    t0 = time.time()

    for shard in shards:
        tbl = pq.read_table(shard)
        rows = tbl.to_pylist()
        logger.info(f"{shard.name}: {len(rows)} rows")

        for i in range(0, len(rows), BATCH):
            batch = rows[i : i + BATCH]
            coll.insert([
                [r["id"] for r in batch],
                [r["paper_id"] for r in batch],
                [r["chunk_text"] for r in batch],
                [r["section_title"] for r in batch],
                [r["chunk_index"] for r in batch],
                [list(r["embedding"]) for r in batch],
                [r["page_number"] for r in batch],
                [r["created_at"] for r in batch],
            ])
            total += len(batch)

        coll.flush()
        rate = total / (time.time() - t0)
        logger.info(f"Cumulative {total} rows ({rate:.0f}/s)")

    logger.info(f"DONE: imported {total} rows in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
