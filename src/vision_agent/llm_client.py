"""HTTP client for LLM vision/text analysis via llama.cpp server.

Supports two modes:
1. Vision mode (multimodal model like Pixtral): sends image + caption
2. Caption mode (text-only model like Qwen): generates enhanced summary from caption text

The mode is auto-detected based on whether the server supports image input.
"""

import logging
import time
from typing import Optional

import requests

from src.common.config import VisionSettings, get_settings

logger = logging.getLogger(__name__)

_supports_vision = None


def _check_vision_support(settings: VisionSettings) -> bool:
    """Check if the server supports multimodal (image) input."""
    global _supports_vision
    if _supports_vision is not None:
        return _supports_vision

    # Try a simple health/model check
    try:
        url = f"{settings.server_url}/v1/models"
        resp = requests.get(url, timeout=5)
        if resp.ok:
            data = resp.json()
            # Check if model name suggests vision capability
            model_id = data.get("data", [{}])[0].get("id", "")
            _supports_vision = any(kw in model_id.lower() for kw in ["pixtral", "llava", "vision", "vl"])
            logger.info(f"Vision support: {_supports_vision} (model: {model_id})")
            return _supports_vision
    except Exception:
        pass

    _supports_vision = False
    logger.info("Vision support: False (falling back to caption-based analysis)")
    return False


def analyze_image(
    image_b64: str,
    caption: str = "",
    settings: Optional[VisionSettings] = None,
) -> dict:
    """Analyze a technical diagram.

    If the server supports vision, sends the image directly.
    Otherwise, generates an enhanced summary from the caption text.

    Returns:
        dict with keys: summary, diagram_type, inference_time_seconds
    """
    settings = settings or get_settings().vision

    if _check_vision_support(settings):
        return _analyze_with_vision(image_b64, caption, settings)
    else:
        return _analyze_with_caption(caption, settings)


def _analyze_with_vision(
    image_b64: str,
    caption: str,
    settings: VisionSettings,
) -> dict:
    """Send image to a multimodal model for analysis."""
    url = f"{settings.server_url}/v1/chat/completions"

    system_prompt = (
        "You are an expert at analyzing technical diagrams from academic papers. "
        "For each image, provide:\n"
        "1. DIAGRAM_TYPE: One of [architecture, flowchart, table, graph, photo, equation, other]\n"
        "2. SUMMARY: A detailed semantic description of what the diagram shows.\n\n"
        "Format your response as:\n"
        "DIAGRAM_TYPE: <type>\n"
        "SUMMARY: <detailed description>"
    )

    user_content = []
    if caption:
        user_content.append({
            "type": "text",
            "text": f'This figure has the caption: "{caption}"\n\nAnalyze this technical diagram:',
        })
    else:
        user_content.append({"type": "text", "text": "Analyze this technical diagram:"})

    user_content.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
    })

    payload = {
        "model": settings.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": 1024,
        "temperature": 0.1,
    }

    return _send_request(url, payload, settings)


def _analyze_with_caption(
    caption: str,
    settings: VisionSettings,
) -> dict:
    """Use a text-only model to generate enhanced analysis from caption."""
    url = f"{settings.server_url}/v1/chat/completions"

    if not caption:
        return {
            "summary": "No caption available for this figure.",
            "diagram_type": "other",
            "inference_time_seconds": 0.0,
        }

    system_prompt = (
        "You are an expert at analyzing technical figures from academic papers. "
        "Given a figure caption from a research paper, provide:\n"
        "1. DIAGRAM_TYPE: One of [architecture, flowchart, table, graph, photo, equation, other]\n"
        "2. SUMMARY: An enhanced, detailed description expanding on the caption. "
        "Infer what the diagram likely shows based on the caption, including:\n"
        "   - The type of visualization or diagram\n"
        "   - Key components or data being presented\n"
        "   - The significance in a research context\n\n"
        "Format your response as:\n"
        "DIAGRAM_TYPE: <type>\n"
        "SUMMARY: <detailed description>"
    )

    payload = {
        "model": settings.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f'Analyze this figure caption from a research paper:\n\n"{caption}"'},
        ],
        "max_tokens": 512,
        "temperature": 0.1,
    }

    return _send_request(url, payload, settings)


def _send_request(url: str, payload: dict, settings: VisionSettings) -> dict:
    """Send request to LLM server and parse the structured response."""
    start_time = time.time()
    response = requests.post(url, json=payload, timeout=settings.request_timeout)
    response.raise_for_status()
    inference_time = time.time() - start_time

    result = response.json()
    content = result["choices"][0]["message"]["content"]

    # Parse structured response
    diagram_type = "other"
    summary = content

    if "DIAGRAM_TYPE:" in content:
        parts = content.split("SUMMARY:", 1)
        type_line = parts[0].replace("DIAGRAM_TYPE:", "").strip().lower()
        valid_types = {"architecture", "flowchart", "table", "graph", "photo", "equation", "other"}
        diagram_type = type_line if type_line in valid_types else "other"
        if len(parts) > 1:
            summary = parts[1].strip()

    logger.info(
        f"LLM analysis complete: type={diagram_type}, "
        f"summary_len={len(summary)}, time={inference_time:.1f}s"
    )

    return {
        "summary": summary,
        "diagram_type": diagram_type,
        "inference_time_seconds": round(inference_time, 2),
    }
