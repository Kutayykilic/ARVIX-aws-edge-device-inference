"""PDF parsing with PyMuPDF: extract images and text blocks."""

import base64
import io
import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import requests
from PIL import Image

logger = logging.getLogger(__name__)


def download_pdf(url: str, timeout: int = 60) -> bytes:
    """Download a PDF from a URL or read from local file."""
    if url.startswith("file://"):
        local_path = Path(url[7:])
        logger.info(f"Reading local PDF: {local_path}")
        data = local_path.read_bytes()
        logger.info(f"Read {len(data)} bytes from disk")
        return data

    logger.info(f"Downloading PDF: {url}")
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    logger.info(f"Downloaded {len(response.content)} bytes")
    return response.content


def extract_images(pdf_bytes: bytes, min_size: int = 100) -> list[dict]:
    """Extract images from a PDF.

    Returns list of dicts with keys:
        image_b64, page_number, image_width, image_height, xref, bbox
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        image_list = page.get_images(full=True)

        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            try:
                pix = fitz.Pixmap(doc, xref)

                # Skip very small images (icons, bullets, etc.)
                if pix.width < min_size or pix.height < min_size:
                    continue

                # Convert CMYK to RGB if needed
                if pix.n > 4:
                    pix = fitz.Pixmap(fitz.csRGB, pix)

                # Convert to PNG bytes
                img_data = pix.tobytes("png")
                img_b64 = base64.b64encode(img_data).decode("utf-8")

                images.append({
                    "image_b64": img_b64,
                    "page_number": page_num + 1,
                    "image_width": pix.width,
                    "image_height": pix.height,
                    "xref": xref,
                })

                logger.info(
                    f"  Extracted image: page={page_num + 1}, "
                    f"size={pix.width}x{pix.height}, xref={xref}"
                )

            except Exception as e:
                logger.warning(f"  Failed to extract image xref={xref}: {e}")

    doc.close()
    logger.info(f"Extracted {len(images)} images from PDF")
    return images


def extract_text_blocks(pdf_bytes: bytes) -> list[dict]:
    """Extract text blocks from a PDF, grouped by section.

    Returns list of dicts with keys:
        text, section_title, page_number, block_index
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    blocks = []
    current_section = ""
    block_index = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_dict = page.get_text("dict")

        for block in page_dict.get("blocks", []):
            if block["type"] != 0:  # text blocks only
                continue

            text_parts = []
            max_font_size = 0

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text_parts.append(span["text"])
                    max_font_size = max(max_font_size, span["size"])

            text = " ".join(text_parts).strip()
            if not text or len(text) < 10:
                continue

            # Detect section headers by font size (>= 12pt typically)
            if max_font_size >= 12 and len(text) < 200:
                current_section = text

            blocks.append({
                "text": text,
                "section_title": current_section,
                "page_number": page_num + 1,
                "block_index": block_index,
            })
            block_index += 1

    doc.close()
    logger.info(f"Extracted {len(blocks)} text blocks from PDF")
    return blocks


def associate_captions(
    images: list[dict],
    text_blocks: list[dict],
) -> list[tuple[dict, str, str]]:
    """Associate captions with images based on proximity and 'Figure N' patterns.

    Returns list of (image, figure_label, caption) tuples.
    """
    # Find caption blocks
    fig_pattern = re.compile(
        r"^(Fig(?:ure)?\.?\s*\d+[a-z]?)\s*[:\.]?\s*(.*)",
        re.IGNORECASE | re.DOTALL,
    )

    captions_by_page = {}
    for block in text_blocks:
        match = fig_pattern.match(block["text"])
        if match:
            page = block["page_number"]
            if page not in captions_by_page:
                captions_by_page[page] = []
            captions_by_page[page].append({
                "figure_label": match.group(1).strip(),
                "caption": match.group(2).strip() if match.group(2) else block["text"],
            })

    # Associate each image with the nearest caption on the same page
    results = []
    fig_counter = 0
    for img in images:
        page = img["page_number"]
        page_captions = captions_by_page.get(page, [])

        if page_captions:
            cap = page_captions.pop(0)
            results.append((img, cap["figure_label"], cap["caption"]))
        else:
            fig_counter += 1
            results.append((img, f"Figure {fig_counter}", ""))

    return results
