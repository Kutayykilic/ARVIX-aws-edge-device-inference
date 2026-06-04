"""Fetcher Agent: Poll arXiv API and publish papers to Kafka."""

import signal
import time

from src.common.config import get_settings
from src.common.kafka_utils import create_producer, publish
from src.common.logging_setup import setup_logging
from src.fetcher_agent.arxiv_client import fetch_papers

logger = setup_logging("fetcher")

running = True


def handle_shutdown(signum, frame):
    global running
    logger.info("Shutdown signal received")
    running = False


def main():
    global running
    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    settings = get_settings()

    logger.info("=" * 60)
    logger.info("FETCHER AGENT starting up")
    logger.info(f"  Categories: {settings.arxiv.categories}")
    logger.info(f"  Max results per poll: {settings.arxiv.max_results}")
    logger.info(f"  Poll interval: {settings.arxiv.poll_interval_minutes} min")
    logger.info(f"  Kafka: {settings.kafka.bootstrap_servers}")
    logger.info("=" * 60)

    producer = create_producer()
    seen_papers = set()

    while running:
        try:
            logger.info("Polling arXiv for new papers...")
            papers = fetch_papers()

            new_count = 0
            for paper in papers:
                if paper.paper_id in seen_papers:
                    logger.info(f"  Skipping already-seen paper: {paper.paper_id}")
                    continue

                publish(
                    producer,
                    topic=settings.kafka.topic_raw_papers,
                    key=paper.paper_id,
                    value=paper,
                )
                seen_papers.add(paper.paper_id)
                new_count += 1

                logger.info(
                    f"  [{paper.trace_id}] Published: {paper.paper_id} - "
                    f"{paper.title[:80]}..."
                )

            logger.info(
                f"Poll complete: {new_count} new papers "
                f"(total seen: {len(seen_papers)})"
            )

        except Exception as e:
            logger.error(f"Error during fetch cycle: {e}", exc_info=True)

        # Wait for next poll cycle
        logger.info(
            f"Sleeping {settings.arxiv.poll_interval_minutes} minutes "
            f"until next poll..."
        )
        for _ in range(settings.arxiv.poll_interval_minutes * 60):
            if not running:
                break
            time.sleep(1)

    producer.close()
    logger.info("Fetcher Agent shut down")


if __name__ == "__main__":
    main()
