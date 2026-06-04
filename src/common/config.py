"""Centralized configuration using Pydantic Settings."""

import os
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings


class KafkaSettings(BaseSettings):
    bootstrap_servers: str = Field(default="kafka:9092", alias="KAFKA_BOOTSTRAP_SERVERS")
    topic_raw_papers: str = Field(default="raw-papers", alias="KAFKA_TOPIC_RAW_PAPERS")
    topic_visual_assets: str = Field(default="visual-assets", alias="KAFKA_TOPIC_VISUAL_ASSETS")
    topic_text_blocks: str = Field(default="text-blocks", alias="KAFKA_TOPIC_TEXT_BLOCKS")
    auto_offset_reset: str = "earliest"
    enable_auto_commit: bool = False
    max_poll_records: int = 10
    max_request_size: int = 5242880  # 5MB


class MilvusSettings(BaseSettings):
    host: str = Field(default="milvus-standalone", alias="MILVUS_HOST")
    port: int = Field(default=19530, alias="MILVUS_PORT")
    collection_visual_summaries: str = "visual_summaries"
    collection_text_chunks: str = "text_chunks"
    embedding_dim: int = 384
    index_type: str = "IVF_FLAT"
    metric_type: str = "COSINE"


class VisionSettings(BaseSettings):
    model_config = {"populate_by_name": True}
    server_url: str = Field(default="http://vision-server:8090", alias="VISION_SERVER_URL")
    model_name: str = Field(default="qwen2.5-3b-instruct", alias="VISION_MODEL_NAME")
    max_image_size: int = 1024
    request_timeout: int = 120


class EmbeddingSettings(BaseSettings):
    model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    dim: int = Field(default=384, alias="EMBEDDING_DIM")
    batch_size: int = 32


class ArxivSettings(BaseSettings):
    categories: list[str] = ["cs.CV", "cs.AI"]
    max_results: int = 10
    poll_interval_minutes: int = 30


class OutputSettings(BaseSettings):
    images_dir: str = Field(default="./output/images", alias="OUTPUT_DIR")
    logs_dir: str = Field(default="./logs", alias="LOG_DIR")

    def ensure_dirs(self):
        Path(self.images_dir).mkdir(parents=True, exist_ok=True)
        Path(self.logs_dir).mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    kafka: KafkaSettings = KafkaSettings()
    milvus: MilvusSettings = MilvusSettings()
    vision: VisionSettings = VisionSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    arxiv: ArxivSettings = ArxivSettings()
    output: OutputSettings = OutputSettings()

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


# Global singleton
_settings = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
