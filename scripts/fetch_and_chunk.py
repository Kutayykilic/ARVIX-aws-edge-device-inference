#!/usr/bin/env python3
"""Standalone job: fetch latest arXiv papers and ingest text chunks into Milvus.

Bypasses Kafka/Spark/Router for a simpler, direct pipeline when all you want
is text content. Images are NOT processed here.

Usage:
    python scripts/fetch_and_chunk.py \\
        --categories cs.CV cs.AI \\
        --max-results 50 \\
        --since-days 30
"""

import argparse
import sys
import time
import tempfile
import urllib.request
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, ".")

from src.common.embeddings import embed_texts
from src.common.milvus_utils import create_text_chunks_collection, insert_text_chunks
from src.common.logging_setup import setup_logging
from src.data_eng_agent.chunking import chunk_text
from src.router_agent.pdf_parser import extract_text_blocks

logger = setup_logging("fetch_chunk")

ARXIV_API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def search_arxiv(categories: list[str], max_results: int, since_days: int) -> list[dict]:
    """Query arXiv API for papers in categories, sorted newest first."""
    cat_query = " OR ".join(f"cat:{c}" for c in categories)
    params = {
        "search_query": cat_query,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": str(max_results),
    }
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"
    logger.info(f"Querying arXiv: {url}")

    with urllib.request.urlopen(url, timeout=30) as r:
        xml = r.read().decode("utf-8")
    root = ET.fromstring(xml)
    cutoff = datetime.utcnow() - timedelta(days=since_days)

    papers = []
    for entry in root.findall("a:entry", NS):
        pid_full = entry.find("a:id", NS).text
        pid = pid_full.rsplit("/", 1)[-1].split("v")[0]
        title = (entry.find("a:title", NS).text or "").strip().replace("\n", " ")
        published = entry.find("a:published", NS).text
        pub_dt = datetime.strptime(published, "%Y-%m-%dT%H:%M:%SZ")
        if pub_dt < cutoff:
            continue
        pdf_url = None
        for link in entry.findall("a:link", NS):
            if link.get("title") == "pdf":
                pdf_url = link.get("href")
        if not pdf_url:
            continue
        papers.append({"paper_id": pid, "title": title, "pdf_url": pdf_url,
                       "published": published})
    logger.info(f"arXiv returned {len(papers)} papers within {since_days} days")
    return papers


def download_pdf(url: str, dest: Path, timeout: int = 60) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "bigdata-rag/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
            f.write(r.read())
        return dest.stat().st_size > 1000
    except Exception as e:
        logger.warning(f"download failed {url}: {e}")
        return False


def process_paper(paper: dict, collection) -> int:
    """Download PDF, parse, chunk, embed, insert. Returns chunk count."""
    pid = paper["paper_id"]
    safe = pid.replace("/", "_")
    local_pdf = Path(f"data/pdfs/{safe}.pdf")

    if not local_pdf.exists() or local_pdf.stat().st_size < 1000:
        local_pdf.parent.mkdir(parents=True, exist_ok=True)
        if not download_pdf(paper["pdf_url"], local_pdf):
            return 0

    try:
        with open(local_pdf, "rb") as f:
            pdf_bytes = f.read()
        blocks = extract_text_blocks(pdf_bytes)
    except Exception as e:
        logger.warning(f"parse failed {pid}: {e}")
        return 0

    all_chunks = []
    for block in blocks:
        text = block.get("text", "").strip()
        if len(text) < 50:
            continue
        cs = chunk_text(
            text=text,
            paper_id=pid,
            section_title=block.get("section_title", ""),
            page_number=block.get("page_number", 0),
            chunk_size=512,
            overlap=64,
        )
        all_chunks.extend(cs)
    if not all_chunks:
        return 0

    embeddings = embed_texts([c["chunk_text"] for c in all_chunks])
    now = int(datetime.utcnow().timestamp())
    records = []
    for i, c in enumerate(all_chunks):
        records.append({
            "id": f"{pid}_chunk_{i}"[:128],
            "paper_id": pid[:32],
            "chunk_text": c["chunk_text"][:4096],
            "section_title": c["section_title"][:256],
            "chunk_index": i,
            "embedding": embeddings[i],
            "page_number": c.get("page_number", 0),
            "created_at": now,
        })
    try:
        insert_text_chunks(collection, records)
    except Exception as e:
        logger.error(f"insert failed {pid}: {e}")
        return 0
    return len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["cs.CV", "cs.AI"])
    ap.add_argument("--max-results", type=int, default=50)
    ap.add_argument("--since-days", type=int, default=60)
    ap.add_argument("--sleep", type=float, default=3.0,
                    help="Seconds between PDF downloads (arXiv courtesy)")
    args = ap.parse_args()

    papers = search_arxiv(args.categories, args.max_results, args.since_days)
    if not papers:
        logger.error("No papers returned")
        sys.exit(1)

    collection = create_text_chunks_collection()
    total_chunks = 0
    for i, p in enumerate(papers):
        logger.info(f"[{i+1}/{len(papers)}] {p['paper_id']}: {p['title'][:70]}")
        n = process_paper(p, collection)
        total_chunks += n
        logger.info(f"  → {n} chunks (total {total_chunks})")
        time.sleep(args.sleep)

    logger.info(f"DONE: {total_chunks} chunks from {len(papers)} papers")


if __name__ == "__main__":
    main()
