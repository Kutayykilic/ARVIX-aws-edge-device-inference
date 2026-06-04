"""Create Milvus collections (idempotent)."""

import sys
sys.path.insert(0, ".")

from src.common.milvus_utils import (
    create_visual_summaries_collection,
    create_text_chunks_collection,
)
from src.common.logging_setup import setup_logging

logger = setup_logging("setup")


def main():
    logger.info("Creating Milvus collections...")
    create_visual_summaries_collection()
    create_text_chunks_collection()
    logger.info("All collections ready!")


if __name__ == "__main__":
    main()
