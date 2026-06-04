"""arXiv API client for fetching new papers."""

import logging
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Optional

from src.common.config import ArxivSettings, get_settings
from src.common.schemas import RawPaperMessage

logger = logging.getLogger(__name__)

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"


def fetch_papers(settings: Optional[ArxivSettings] = None) -> list[RawPaperMessage]:
    """Fetch latest papers from arXiv in the configured categories."""
    settings = settings or get_settings().arxiv

    # Build query: cat:cs.CV OR cat:cs.AI
    category_query = "+OR+".join(f"cat:{cat}" for cat in settings.categories)
    params = {
        "search_query": category_query,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": str(settings.max_results),
    }

    url = f"{ARXIV_API_URL}?{urllib.parse.urlencode(params, safe='+:')}"
    logger.info(f"Fetching from arXiv: {url}")

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=30) as response:
        xml_data = response.read()

    root = ET.fromstring(xml_data)
    papers = []

    for entry in root.findall(f"{ATOM_NS}entry"):
        paper_id = _extract_paper_id(entry.find(f"{ATOM_NS}id").text)
        title = entry.find(f"{ATOM_NS}title").text.strip().replace("\n", " ")
        abstract = entry.find(f"{ATOM_NS}summary").text.strip().replace("\n", " ")
        published = entry.find(f"{ATOM_NS}published").text

        authors = [
            author.find(f"{ATOM_NS}name").text
            for author in entry.findall(f"{ATOM_NS}author")
        ]

        categories = [
            cat.get("term")
            for cat in entry.findall(f"{ARXIV_NS}primary_category")
        ]
        categories.extend(
            cat.get("term")
            for cat in entry.findall(f"{ATOM_NS}category")
            if cat.get("term") not in categories
        )

        # Find PDF link
        pdf_url = ""
        for link in entry.findall(f"{ATOM_NS}link"):
            if link.get("title") == "pdf":
                pdf_url = link.get("href")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"

        paper = RawPaperMessage(
            paper_id=paper_id,
            title=title,
            authors=authors,
            abstract=abstract,
            categories=categories,
            published_date=published,
            pdf_url=pdf_url,
        )
        papers.append(paper)

    logger.info(f"Fetched {len(papers)} papers from arXiv")
    return papers


def _extract_paper_id(arxiv_url: str) -> str:
    """Extract paper ID from arXiv URL (e.g., 'http://arxiv.org/abs/2301.12345v1' -> '2301.12345')."""
    raw_id = arxiv_url.rstrip("/").split("/")[-1]
    # Remove version suffix
    if "v" in raw_id:
        raw_id = raw_id.rsplit("v", 1)[0]
    return raw_id
