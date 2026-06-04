#!/usr/bin/env python3
"""Export Milvus text_chunks collection to Parquet shards on S3.

Runs on the Milvus EC2 host. Iterates the collection in shards of SHARD_ROWS
rows each, writes one .parquet per shard, syncs to S3.

Usage:
    MILVUS_HOST=localhost python3 export_to_parquet.py \
        --bucket kutay97-rag-pdfs-2026 --prefix parquet
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pymilvus import Collection, connections

SHARD_ROWS = 50_000
FIELDS = [
    "id", "paper_id", "chunk_text", "section_title",
    "chunk_index", "embedding", "page_number", "created_at",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="parquet")
    ap.add_argument("--collection", default="text_chunks")
    args = ap.parse_args()

    host = os.environ.get("MILVUS_HOST", "localhost")
    connections.connect(host=host, port=19530)
    coll = Collection(args.collection)
    coll.load()
    total_in_milvus = coll.num_entities
    print(f"Collection has {total_in_milvus} rows; sharding {SHARD_ROWS}/file")

    out = Path(tempfile.mkdtemp(prefix="export_"))
    s3_target = f"s3://{args.bucket}/{args.prefix}/"

    it = coll.query_iterator(
        batch_size=10_000,
        output_fields=FIELDS,
        expr="",
    )

    shard_idx = 0
    buffer = []
    total = 0
    t0 = time.time()

    def flush(buf, idx):
        if not buf:
            return
        path = out / f"shard_{idx:04d}.parquet"
        cols = {f: [r[f] for r in buf] for f in FIELDS}
        table = pa.Table.from_pydict(cols)
        pq.write_table(table, path, compression="zstd")
        print(f"  wrote {path.name}: {len(buf)} rows ({path.stat().st_size//1024//1024} MB)")
        subprocess.check_call(
            ["aws", "s3", "cp", str(path), f"{s3_target}{path.name}",
             "--quiet", "--no-progress"]
        )
        path.unlink()

    while True:
        batch = it.next()
        if not batch:
            break
        buffer.extend(batch)
        total += len(batch)
        while len(buffer) >= SHARD_ROWS:
            flush(buffer[:SHARD_ROWS], shard_idx)
            buffer = buffer[SHARD_ROWS:]
            shard_idx += 1
        if total % 100_000 == 0:
            print(f"... {total}/{total_in_milvus} rows, "
                  f"{total/(time.time()-t0):.0f}/s")

    flush(buffer, shard_idx)
    print(f"DONE: {total} rows in {shard_idx + 1} shards "
          f"({(time.time()-t0)/60:.1f} min) → {s3_target}")


if __name__ == "__main__":
    main()
