"""Health check: verify all services are reachable."""

import sys
sys.path.insert(0, ".")

import requests
from kafka import KafkaProducer
from src.common.config import get_settings
from src.common.logging_setup import setup_logging

logger = setup_logging("health")


def check_kafka():
    try:
        settings = get_settings().kafka
        producer = KafkaProducer(
            bootstrap_servers=settings.bootstrap_servers,
            request_timeout_ms=5000,
        )
        producer.close()
        logger.info("[OK] Kafka is reachable")
        return True
    except Exception as e:
        logger.error(f"[FAIL] Kafka: {e}")
        return False


def check_milvus():
    try:
        from pymilvus import connections
        settings = get_settings().milvus
        connections.connect(host=settings.host, port=settings.port, timeout=5)
        connections.disconnect("default")
        logger.info("[OK] Milvus is reachable")
        return True
    except Exception as e:
        logger.error(f"[FAIL] Milvus: {e}")
        return False


def check_vision_server():
    try:
        settings = get_settings().vision
        url = f"{settings.server_url}/health"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            logger.info("[OK] Vision server is reachable")
            return True
        else:
            logger.error(f"[FAIL] Vision server returned {resp.status_code}")
            return False
    except Exception as e:
        logger.error(f"[FAIL] Vision server: {e}")
        return False


def main():
    logger.info("=" * 40)
    logger.info("HEALTH CHECK")
    logger.info("=" * 40)

    results = {
        "Kafka": check_kafka(),
        "Milvus": check_milvus(),
        "Vision Server": check_vision_server(),
    }

    logger.info("-" * 40)
    all_ok = all(results.values())
    for name, ok in results.items():
        status = "OK" if ok else "FAIL"
        logger.info(f"  {name}: {status}")

    logger.info(f"\nOverall: {'ALL OK' if all_ok else 'SOME FAILURES'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
