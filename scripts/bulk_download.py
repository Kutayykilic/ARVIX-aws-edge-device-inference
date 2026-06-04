#!/usr/bin/env python3
"""Bulk download arXiv papers (PDFs) for cs.CV and cs.AI.

Uses arXiv OAI-PMH to harvest metadata, then downloads PDFs in parallel
with respectful rate limiting.

Target: ~40-50 GB of PDFs (~10,000-15,000 papers).

Usage:
    python3 scripts/bulk_download.py --output-dir ./data/pdfs --max-papers 15000
"""

import argparse
import json
import os
import sys
import time
import logging
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/bulk_download.log"),
    ],
)
logger = logging.getLogger(__name__)

OAI_BASE = "http://export.arxiv.org/oai2"
ARXIV_NS = "{http://arxiv.org/OAI/arXivRaw/}"
OAI_NS = "{http://www.openarchives.org/OAI/2.0/}"

# arXiv rate limit: be respectful
METADATA_DELAY = 1.0       # seconds between OAI requests
PDF_DELAY = 0.5            # seconds between PDF downloads per worker
MAX_WORKERS = 4            # parallel download threads
RETRY_ATTEMPTS = 3
RETRY_DELAY = 5


def harvest_metadata(categories, max_papers, output_dir):
    """Harvest paper metadata via OAI-PMH for given categories.

    arXiv OAI sets use the parent (e.g. 'cs') — we filter by subcategory
    (cs.CV, cs.AI) from the record metadata.

    Returns list of dicts with paper_id, title, categories, pdf_url.
    """
    metadata_file = output_dir / "metadata.jsonl"
    papers = []

    # Load existing metadata for resume
    if metadata_file.exists():
        with open(metadata_file) as f:
            for line in f:
                papers.append(json.loads(line))
        logger.info(f"Loaded {len(papers)} existing paper records from {metadata_file}")
        if len(papers) >= max_papers:
            return papers[:max_papers]

    seen_ids = {p["paper_id"] for p in papers}
    target_cats = set(categories)  # e.g. {"cs.CV", "cs.AI"}

    # OAI sets are top-level: "cs", "math", etc. Deduplicate.
    oai_sets = sorted({cat.split(".")[0] for cat in categories})

    for oai_set in oai_sets:
        if len(papers) >= max_papers:
            break

        logger.info(f"Harvesting metadata from OAI set '{oai_set}' (filtering for {categories})...")
        resumption_token = None
        batch = 0

        while len(papers) < max_papers:
            try:
                if resumption_token:
                    url = f"{OAI_BASE}?verb=ListRecords&resumptionToken={resumption_token}"
                else:
                    url = (
                        f"{OAI_BASE}?verb=ListRecords"
                        f"&metadataPrefix=arXivRaw"
                        f"&set={oai_set}"
                    )

                logger.info(f"  Fetching batch {batch} (total so far: {len(papers)})...")
                req = urllib.request.Request(url)
                req.add_header("User-Agent", "ArxivRAGPipeline/1.0 (research project)")

                with urllib.request.urlopen(req, timeout=60) as response:
                    xml_data = response.read()

                root = ET.fromstring(xml_data)

                # Check for errors
                error = root.find(f"{OAI_NS}error")
                if error is not None:
                    logger.warning(f"  OAI error: {error.text}")
                    break

                # Parse records
                list_records = root.find(f"{OAI_NS}ListRecords")
                if list_records is None:
                    logger.warning("  No ListRecords found")
                    break

                records = list_records.findall(f"{OAI_NS}record")
                new_in_batch = 0

                for record in records:
                    if len(papers) >= max_papers:
                        break

                    metadata = record.find(f"{OAI_NS}metadata")
                    if metadata is None:
                        continue

                    arxiv_raw = metadata.find(f"{ARXIV_NS}arXivRaw")
                    if arxiv_raw is None:
                        continue

                    paper_id_elem = arxiv_raw.find(f"{ARXIV_NS}id")
                    if paper_id_elem is None:
                        continue

                    paper_id = paper_id_elem.text.strip()
                    if paper_id in seen_ids:
                        continue

                    title_elem = arxiv_raw.find(f"{ARXIV_NS}title")
                    title = title_elem.text.strip() if title_elem is not None else ""

                    cats_elem = arxiv_raw.find(f"{ARXIV_NS}categories")
                    cats = cats_elem.text.strip() if cats_elem is not None else ""

                    # Filter: paper must have at least one target category
                    paper_cats = set(cats.split())
                    if not paper_cats.intersection(target_cats):
                        continue

                    paper = {
                        "paper_id": paper_id,
                        "title": title,
                        "categories": cats,
                        "pdf_url": f"https://arxiv.org/pdf/{paper_id}.pdf",
                    }
                    papers.append(paper)
                    seen_ids.add(paper_id)
                    new_in_batch += 1

                logger.info(f"  Batch {batch}: {new_in_batch} new papers from {len(records)} records")

                # Check for resumption token
                token_elem = list_records.find(f"{OAI_NS}resumptionToken")
                if token_elem is not None and token_elem.text:
                    resumption_token = token_elem.text.strip()
                else:
                    logger.info(f"  No more pages for {category}")
                    break

                batch += 1
                time.sleep(METADATA_DELAY)

            except urllib.error.HTTPError as e:
                if e.code == 503:
                    retry_after = int(e.headers.get("Retry-After", 30))
                    logger.warning(f"  Rate limited, waiting {retry_after}s...")
                    time.sleep(retry_after)
                else:
                    logger.error(f"  HTTP error {e.code}: {e}")
                    time.sleep(10)
            except Exception as e:
                logger.error(f"  Error fetching metadata: {e}")
                time.sleep(10)

    # Save metadata
    with open(metadata_file, "w") as f:
        for paper in papers:
            f.write(json.dumps(paper) + "\n")

    logger.info(f"Total metadata harvested: {len(papers)} papers")
    return papers[:max_papers]


def download_pdf(paper, output_dir, worker_id=0):
    """Download a single PDF. Returns (paper_id, success, size_bytes)."""
    paper_id = paper["paper_id"]
    # Handle old-style IDs (e.g., "hep-ph/0001234") and new (e.g., "2301.12345")
    safe_name = paper_id.replace("/", "_")
    pdf_path = output_dir / f"{safe_name}.pdf"

    # Skip if already downloaded
    if pdf_path.exists() and pdf_path.stat().st_size > 1000:
        return (paper_id, True, pdf_path.stat().st_size, True)  # skipped

    for attempt in range(RETRY_ATTEMPTS):
        try:
            req = urllib.request.Request(paper["pdf_url"])
            req.add_header("User-Agent", "ArxivRAGPipeline/1.0 (research project)")

            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read()

            if len(data) < 1000:
                logger.warning(f"[W{worker_id}] {paper_id}: PDF too small ({len(data)} bytes), skipping")
                return (paper_id, False, 0, False)

            pdf_path.write_bytes(data)
            time.sleep(PDF_DELAY)  # Rate limit
            return (paper_id, True, len(data), False)

        except urllib.error.HTTPError as e:
            if e.code == 503:
                wait = int(e.headers.get("Retry-After", RETRY_DELAY * (attempt + 1)))
                logger.warning(f"[W{worker_id}] {paper_id}: 503, waiting {wait}s (attempt {attempt+1})")
                time.sleep(wait)
            elif e.code == 404:
                logger.warning(f"[W{worker_id}] {paper_id}: 404 not found, skipping")
                return (paper_id, False, 0, False)
            else:
                logger.warning(f"[W{worker_id}] {paper_id}: HTTP {e.code} (attempt {attempt+1})")
                time.sleep(RETRY_DELAY * (attempt + 1))
        except Exception as e:
            logger.warning(f"[W{worker_id}] {paper_id}: {e} (attempt {attempt+1})")
            time.sleep(RETRY_DELAY * (attempt + 1))

    return (paper_id, False, 0, False)


def bulk_download(papers, output_dir, max_workers=MAX_WORKERS):
    """Download PDFs in parallel with progress tracking."""
    pdf_dir = output_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    progress_file = output_dir / "download_progress.json"

    total = len(papers)
    downloaded = 0
    skipped = 0
    failed = 0
    total_bytes = 0
    start_time = time.time()

    # Count already-downloaded
    for p in papers:
        safe_name = p["paper_id"].replace("/", "_")
        pdf_path = pdf_dir / f"{safe_name}.pdf"
        if pdf_path.exists() and pdf_path.stat().st_size > 1000:
            skipped += 1
            total_bytes += pdf_path.stat().st_size

    if skipped > 0:
        logger.info(f"Resuming: {skipped} already downloaded ({total_bytes / 1e9:.1f} GB)")

    remaining = [p for p in papers if not (pdf_dir / f"{p['paper_id'].replace('/', '_')}.pdf").exists()
                 or (pdf_dir / f"{p['paper_id'].replace('/', '_')}.pdf").stat().st_size <= 1000]

    logger.info(f"Downloading {len(remaining)} remaining PDFs with {max_workers} workers...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(download_pdf, paper, pdf_dir, i % max_workers): paper
            for i, paper in enumerate(remaining)
        }

        for future in as_completed(futures):
            paper_id, success, size, was_skipped = future.result()
            if success and not was_skipped:
                downloaded += 1
                total_bytes += size
            elif not success:
                failed += 1

            completed = downloaded + skipped + failed
            elapsed = time.time() - start_time

            if completed % 50 == 0 or completed == total:
                gb = total_bytes / 1e9
                rate = downloaded / elapsed if elapsed > 0 else 0
                eta_remaining = (len(remaining) - downloaded - failed) / rate / 3600 if rate > 0 else 0
                logger.info(
                    f"Progress: {completed}/{total} "
                    f"(downloaded={downloaded}, skipped={skipped}, failed={failed}) | "
                    f"{gb:.2f} GB | {rate:.1f} papers/sec | ETA: {eta_remaining:.1f}h"
                )

                # Save progress
                progress = {
                    "total": total,
                    "downloaded": downloaded + skipped,
                    "failed": failed,
                    "total_bytes": total_bytes,
                    "total_gb": round(gb, 2),
                    "last_updated": datetime.utcnow().isoformat(),
                }
                progress_file.write_text(json.dumps(progress, indent=2))

    elapsed = time.time() - start_time
    gb = total_bytes / 1e9

    logger.info("=" * 60)
    logger.info(f"DOWNLOAD COMPLETE")
    logger.info(f"  Total papers: {total}")
    logger.info(f"  Downloaded: {downloaded}")
    logger.info(f"  Skipped (existing): {skipped}")
    logger.info(f"  Failed: {failed}")
    logger.info(f"  Total size: {gb:.2f} GB")
    logger.info(f"  Time: {elapsed/3600:.1f} hours")
    logger.info("=" * 60)

    return {
        "downloaded": downloaded + skipped,
        "failed": failed,
        "total_gb": gb,
    }


def main():
    parser = argparse.ArgumentParser(description="Bulk download arXiv papers")
    parser.add_argument("--output-dir", default="./data", help="Output directory")
    parser.add_argument("--max-papers", type=int, default=15000, help="Max papers to download")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Parallel download workers")
    parser.add_argument("--categories", nargs="+", default=["cs.CV", "cs.AI"], help="arXiv categories")
    parser.add_argument("--metadata-only", action="store_true", help="Only harvest metadata, no PDFs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    logger.info("=" * 60)
    logger.info("arXiv BULK DOWNLOAD")
    logger.info(f"  Categories: {args.categories}")
    logger.info(f"  Max papers: {args.max_papers}")
    logger.info(f"  Workers: {args.workers}")
    logger.info(f"  Output: {output_dir}")
    logger.info("=" * 60)

    # Step 1: Harvest metadata
    papers = harvest_metadata(args.categories, args.max_papers, output_dir)

    if args.metadata_only:
        logger.info("Metadata-only mode, skipping PDF downloads")
        return

    # Step 2: Download PDFs
    result = bulk_download(papers, output_dir, max_workers=args.workers)

    logger.info(f"\nDataset ready at: {output_dir}")
    logger.info(f"PDFs: {output_dir}/pdfs/")
    logger.info(f"Metadata: {output_dir}/metadata.jsonl")


if __name__ == "__main__":
    main()
