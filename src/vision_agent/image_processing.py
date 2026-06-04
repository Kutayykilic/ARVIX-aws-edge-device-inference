"""Image preprocessing: resize, encode, save to disk."""

import base64
import io
import json
import logging
from pathlib import Path
from typing import Optional

from PIL import Image

from src.common.config import get_settings

logger = logging.getLogger(__name__)


def resize_image_b64(image_b64: str, max_size: int = 1024) -> str:
    """Resize a base64-encoded image if it exceeds max_size pixels."""
    image_data = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(image_data))

    if max(img.size) <= max_size:
        return image_b64

    # Resize maintaining aspect ratio
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    resized_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    logger.info(f"Resized image from {img.size} to fit within {max_size}px")
    return resized_b64


def save_image_to_disk(
    image_b64: str,
    paper_id: str,
    image_id: str,
    output_dir: Optional[str] = None,
) -> Path:
    """Save a base64-encoded image to output/images/{paper_id}/."""
    output_dir = output_dir or get_settings().output.images_dir
    paper_dir = Path(output_dir) / paper_id
    paper_dir.mkdir(parents=True, exist_ok=True)

    # Extract figure name from image_id (e.g., "2301.12345_fig_3" -> "fig_3")
    # Paper IDs contain dots (e.g. "2301.12345"), so split from the right for "fig_N"
    parts = image_id.rsplit("_fig_", 1)
    fig_name = f"fig_{parts[1]}" if len(parts) == 2 else image_id
    image_path = paper_dir / f"{fig_name}.png"

    image_data = base64.b64decode(image_b64)
    image_path.write_bytes(image_data)

    logger.info(f"Saved image to {image_path}")
    return image_path


def save_summary_sidecar(
    paper_id: str,
    image_id: str,
    figure_label: str,
    caption: str,
    vlm_summary: str,
    diagram_type: str,
    model_used: str,
    inference_time: float,
    trace_id: str,
    output_dir: Optional[str] = None,
) -> Path:
    """Save a JSON sidecar file next to the image with the VLM output."""
    from datetime import datetime

    output_dir = output_dir or get_settings().output.images_dir
    paper_dir = Path(output_dir) / paper_id
    paper_dir.mkdir(parents=True, exist_ok=True)

    parts = image_id.rsplit("_fig_", 1)
    fig_name = f"fig_{parts[1]}" if len(parts) == 2 else image_id
    sidecar_path = paper_dir / f"{fig_name}_summary.json"

    sidecar = {
        "image_id": image_id,
        "paper_id": paper_id,
        "image_file": f"{fig_name}.png",
        "figure_label": figure_label,
        "original_caption": caption,
        "vlm_summary": vlm_summary,
        "diagram_type": diagram_type,
        "model_used": model_used,
        "inference_time_seconds": inference_time,
        "timestamp": datetime.utcnow().isoformat(),
        "trace_id": trace_id,
    }

    sidecar_path.write_text(json.dumps(sidecar, indent=2))
    logger.info(f"Saved summary sidecar to {sidecar_path}")
    return sidecar_path
