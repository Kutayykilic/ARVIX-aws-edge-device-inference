# Multi-Agent RAG Pipeline for arXiv Papers

A RAG pipeline that ingests arXiv papers (cs.CV, cs.AI), extracts the figures,
summarizes each one with a local LLM, and serves text and figure search from a
single Milvus vector database. It runs on Kafka, Spark, Milvus,
sentence-transformers, and Qwen2.5, all in Docker.

## Requirements

- Docker and Docker Compose
- An `.env` file in the repo root (an empty one is fine: `touch .env`)
- For the vision server only: an NVIDIA GPU with the `nvidia` Docker runtime,
  a prebuilt `llm-server:latest` image, and a GGUF model on the host at
  `/home/nvidia/models`. The rest of the stack runs without it.

## Run it

```bash
touch .env                # compose reads this; empty is fine

make infra                # Kafka, Milvus, Spark, vision-server
# wait ~30s for Milvus to come up
make collections          # create the Milvus collections

make agents               # fetcher, router, vision, data-eng, auditor
# or `make up` to start infra + agents together
```

The fetcher polls the arXiv API and feeds papers through the pipeline. The
auditor API comes up on port 8000.

## Query it

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What architectures are used for image classification?","top_k":5}'
```

Or open `http://localhost:8000/` in a browser for the search page.

## Watch and stop

```bash
make logs                 # follow all agent logs
make logs-vision          # just the vision agent + server
make down                 # stop everything
```

## Tests

```bash
make test                 # run the full suite (needs the dev deps installed)
```

## Layout

- `src/`: the five agents (fetcher, router, vision, data-eng, auditor) and shared libs in `common/`
- `scripts/`: ingest, eval, and maintenance helpers
- `config/settings.yaml`: pipeline settings
- `aws/`, `AWS_MIGRATION.md`: optional cloud-burst bulk ingest
