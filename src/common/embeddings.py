"""Sentence-transformers embedding wrapper (CPU singleton)."""

import logging
from typing import Optional

from src.common.config import EmbeddingSettings, get_settings

logger = logging.getLogger(__name__)

_model = None


def _get_model():
    """Lazy-load the sentence-transformers model as a singleton."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        settings = get_settings().embedding
        logger.info(f"Loading embedding model: {settings.model}")
        _model = SentenceTransformer(settings.model, device="cpu")
        logger.info(f"Embedding model loaded (dim={settings.dim})")
    return _model


def embed_text(text: str) -> list[float]:
    """Embed a single text string. Returns a list of floats (384-dim)."""
    model = _get_model()
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


def embed_texts(texts: list[str], batch_size: Optional[int] = None) -> list[list[float]]:
    """Embed multiple texts in batch. Returns list of float vectors."""
    model = _get_model()
    batch_size = batch_size or get_settings().embedding.batch_size
    embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    return embeddings.tolist()
