"""Kafka producer/consumer wrappers with JSON serialization."""

import json
import logging
from typing import Optional

from kafka import KafkaProducer, KafkaConsumer
from pydantic import BaseModel

from src.common.config import KafkaSettings, get_settings

logger = logging.getLogger(__name__)


def create_producer(settings: Optional[KafkaSettings] = None) -> KafkaProducer:
    settings = settings or get_settings().kafka
    producer = KafkaProducer(
        bootstrap_servers=settings.bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        max_request_size=settings.max_request_size,
        acks="all",
        retries=3,
    )
    logger.info(f"Kafka producer connected to {settings.bootstrap_servers}")
    return producer


def create_consumer(
    topic: str,
    group_id: str,
    settings: Optional[KafkaSettings] = None,
) -> KafkaConsumer:
    settings = settings or get_settings().kafka
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=settings.bootstrap_servers,
        group_id=group_id,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset=settings.auto_offset_reset,
        enable_auto_commit=settings.enable_auto_commit,
        max_poll_records=settings.max_poll_records,
        fetch_max_bytes=settings.max_request_size,
    )
    logger.info(f"Kafka consumer subscribed to '{topic}' (group={group_id})")
    return consumer


def publish(producer: KafkaProducer, topic: str, key: str, value: BaseModel | dict):
    """Publish a message to a Kafka topic."""
    data = value.model_dump() if isinstance(value, BaseModel) else value
    future = producer.send(topic, key=key, value=data)
    record_metadata = future.get(timeout=10)
    logger.info(
        f"Published to {topic} partition={record_metadata.partition} "
        f"offset={record_metadata.offset} key={key}"
    )
    return record_metadata
