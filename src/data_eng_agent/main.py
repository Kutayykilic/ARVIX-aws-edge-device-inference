"""Data Engineering Agent: Spark Structured Streaming for text processing.

Consumes text blocks from Kafka, chunks them, generates embeddings,
and stores them in Milvus with metadata linking to visual summaries.
"""

import json
import signal
import logging

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, from_json, struct
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    ArrayType,
    FloatType,
)

from src.common.config import get_settings
from src.common.logging_setup import setup_logging
from src.common.milvus_utils import create_text_chunks_collection, insert_text_chunks
from src.common.embeddings import embed_texts
from src.data_eng_agent.chunking import chunk_text

logger = setup_logging("data_eng")


# Kafka message schema
TEXT_BLOCK_SCHEMA = StructType([
    StructField("trace_id", StringType()),
    StructField("paper_id", StringType()),
    StructField("block_id", StringType()),
    StructField("text", StringType()),
    StructField("section_title", StringType()),
    StructField("page_number", IntegerType()),
    StructField("block_index", IntegerType()),
    StructField("source_pdf_url", StringType()),
])


def process_batch(batch_df, batch_id):
    """Process a micro-batch of text blocks: chunk, embed, store in Milvus."""
    if batch_df.isEmpty():
        return

    settings = get_settings()
    rows = batch_df.collect()
    logger.info(f"Batch {batch_id}: Processing {len(rows)} text blocks")

    all_chunks = []
    for row in rows:
        chunks = chunk_text(
            text=row["text"],
            paper_id=row["paper_id"],
            section_title=row["section_title"] or "",
            page_number=row["page_number"] or 0,
            chunk_size=512,
            overlap=64,
        )
        all_chunks.extend(chunks)

    if not all_chunks:
        logger.info(f"Batch {batch_id}: No chunks generated (text too short)")
        return

    logger.info(f"Batch {batch_id}: Generated {len(all_chunks)} chunks, embedding...")

    # Generate embeddings in batch
    texts = [c["chunk_text"] for c in all_chunks]
    embeddings = embed_texts(texts)

    # Prepare Milvus records
    from datetime import datetime
    now = int(datetime.utcnow().timestamp())

    records = []
    for i, chunk in enumerate(all_chunks):
        records.append({
            "id": f"{chunk['paper_id']}_chunk_{chunk['chunk_index']}_{i}",
            "paper_id": chunk["paper_id"],
            "chunk_text": chunk["chunk_text"],
            "section_title": chunk["section_title"],
            "chunk_index": chunk["chunk_index"],
            "embedding": embeddings[i],
            "page_number": chunk["page_number"],
            "created_at": now,
        })

    # Insert into Milvus
    collection = create_text_chunks_collection()
    insert_text_chunks(collection, records)

    logger.info(f"Batch {batch_id}: Stored {len(records)} chunks in Milvus")


def main():
    settings = get_settings()

    logger.info("=" * 60)
    logger.info("DATA ENGINEERING AGENT starting up")
    logger.info(f"  Spark master: {settings.kafka.bootstrap_servers}")
    logger.info(f"  Input topic: {settings.kafka.topic_text_blocks}")
    logger.info("=" * 60)

    spark = (
        SparkSession.builder
        .appName("ArxivTextProcessor")
        .config("spark.jars.packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0")
        .config("spark.sql.streaming.checkpointLocation", "/tmp/spark-checkpoints")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    logger.info("Spark session created")

    # Read from Kafka
    kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", settings.kafka.bootstrap_servers)
        .option("subscribe", settings.kafka.topic_text_blocks)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", 100)
        .load()
    )

    # Parse JSON messages
    parsed_df = (
        kafka_df
        .selectExpr("CAST(value AS STRING) as json_str")
        .select(from_json(col("json_str"), TEXT_BLOCK_SCHEMA).alias("data"))
        .select("data.*")
    )

    # Process each micro-batch
    query = (
        parsed_df.writeStream
        .foreachBatch(process_batch)
        .outputMode("append")
        .option("checkpointLocation", "/tmp/spark-checkpoints/text-processor")
        .trigger(processingTime="10 seconds")
        .start()
    )

    logger.info("Streaming query started, waiting for text blocks...")
    query.awaitTermination()


if __name__ == "__main__":
    main()
