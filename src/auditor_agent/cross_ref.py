"""Citation cross-referencing for retrieved results."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_metadata_cache: dict[str, dict] | None = None


def _load_metadata() -> dict[str, dict]:
    """Load local metadata.jsonl once into an in-memory dict keyed by paper_id."""
    global _metadata_cache
    if _metadata_cache is not None:
        return _metadata_cache
    path = Path("data/metadata.jsonl")
    cache: dict[str, dict] = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if "paper_id" in rec:
                        cache[rec["paper_id"]] = rec
                except Exception:
                    continue
        logger.info(f"Loaded {len(cache)} papers from local metadata")
    else:
        logger.warning(f"No local metadata at {path}")
    _metadata_cache = cache
    return cache


def verify_arxiv_ids(paper_ids: list[str]) -> dict[str, bool]:
    """Verify paper IDs against local metadata.jsonl (no network)."""
    meta = _load_metadata()
    verified = {pid: pid in meta for pid in paper_ids}
    logger.info(f"Verified {sum(verified.values())}/{len(paper_ids)} arXiv IDs (local)")
    return verified


def build_citations(
    text_results: list[dict],
    visual_results: list[dict],
    verified_ids: dict[str, bool],
) -> list[dict]:
    """Build citation list from retrieval results. Merges title from metadata if available."""
    meta = _load_metadata()
    sources = []

    for result in text_results:
        pid = result["paper_id"]
        sources.append({
            "paper_id": pid,
            "arxiv_url": f"https://arxiv.org/abs/{pid}",
            "title": meta.get(pid, {}).get("title", ""),
            "type": "text",
            "content": result["chunk_text"],
            "section": result.get("section_title", ""),
            "score": result["score"],
            "verified": verified_ids.get(pid, False),
        })

    for result in visual_results:
        pid = result["paper_id"]
        sources.append({
            "paper_id": pid,
            "arxiv_url": f"https://arxiv.org/abs/{pid}",
            "title": meta.get(pid, {}).get("title", ""),
            "type": "visual",
            "content": result["summary"],
            "figure_label": result.get("figure_label", ""),
            "diagram_type": result.get("diagram_type", ""),
            "score": result["score"],
            "verified": verified_ids.get(pid, False),
        })

    sources.sort(key=lambda x: x["score"], reverse=True)
    return sources
