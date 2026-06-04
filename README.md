# Multi-Agent RAG Pipeline for arXiv Papers

A production-ready RAG platform that ingests arXiv papers (cs.CV, cs.AI), extracts figures, uses an LLM to generate semantic summaries of diagrams, and makes everything searchable through a unified vector database.

Built from scratch on a Jetson Xavier AGX with a full big-data stack: **Kafka + Spark + Milvus + sentence-transformers + Qwen2.5** — 100% local, no cloud dependencies.

---

## Current Progress

| Component | Status | Scale |
|-----------|--------|-------|
| Dataset downloaded | ✅ Done | **29,698 PDFs (58 GB)** from cs.CV + cs.AI |
| Metadata harvested | ✅ Done | 30,000 paper records via arXiv OAI-PMH |
| Infrastructure | ✅ Milvus stack up | Kafka / Milvus / Spark / Vision server (Qwen2.5-3B) — agents started on demand |
| Images extracted + summarized | ✅ Done (666-paper subset) | **15,209 figure summaries** across **666 papers** (of 29,698) via local Qwen2.5-3B |
| Milvus `visual_summaries` collection | ◐ Partial | 11,603 vectors loaded; **15,209** summaries on disk — bulk reload reconciles the gap |
| Milvus `text_chunks` collection | ✅ Populated | 122,191 local · **2,261,717** from the AWS burst run |
| Auditor Agent (Q&A API) | ✅ Validated | FastAPI on :8000 — Recall@5 ≈ 0.57 at full index (see eval) |
| Tests | ✅ 32/32 passing | Covers all 5 agents |

---

## Architecture

```
┌──────────────┐    ┌──────────┐    ┌───────────────────┐    ┌─────────┐
│ arXiv API    │───▶│ Fetcher  │───▶│ Kafka: raw-papers │───▶│ Router  │
│ OAI-PMH      │    │ Agent    │    │                   │    │ Agent   │
└──────────────┘    └──────────┘    └───────────────────┘    └────┬────┘
                                                                  │
                    ┌─────────────────────────────────────────────┤
                    ▼                                             ▼
          ┌───────────────────┐                       ┌────────────────────┐
          │ Kafka:            │                       │ Kafka:             │
          │ visual-assets     │                       │ text-blocks        │
          └─────────┬─────────┘                       └─────────┬──────────┘
                    │                                           │
                    ▼                                           ▼
          ┌───────────────────┐                       ┌────────────────────┐
          │ Vision Agent      │                       │ Text Consumer      │
          │ (Qwen2.5-3B)      │──────┐                │ (chunk + embed)    │
          └─────────┬─────────┘      │                └─────────┬──────────┘
                    │                │                          │
                    ▼                └──────────────────────────┤
          ┌───────────────────┐                                 │
          │ Milvus:           │                                 │
          │ visual_summaries  │                                 │
          │ (710 records)     │                                 │
          └───────────────────┘                                 │
                                     ┌───────────────────────────
                                     ▼
                           ┌─────────────────────┐
                           │ Milvus:             │
                           │ text_chunks         │
                           │ (122k records,      │
                           │  includes VLM text) │
                           └─────────┬───────────┘
                                     │
                                     ▼
                           ┌──────────────────┐
                           │ Auditor Agent    │
                           │ (FastAPI Q&A +   │
                           │  RAGAS metrics)  │
                           └──────────────────┘
```

### Key Design Decisions

1. **Qwen2.5-3B-Instruct** replaces Pixtral-12B. The existing `llm-server` Docker image on the Jetson was built with an old llama.cpp (commit `caa106d`) that predates Pixtral support. Toolchain upgrade to newer llama.cpp requires CUDA 11+ (Jetson has CUDA 10.2). Qwen2.5-3B analyzes figure captions to generate semantic summaries — less powerful than true vision, but works on the existing toolchain today.

2. **Unified text corpus**: After the Vision Agent produces an image summary, it also pushes that summary back into the `text-blocks` topic. The Text Consumer chunks and embeds it alongside the regular paper text, so a single RAG query searches both modalities naturally.

3. **Images persisted to disk for debugging**: Every extracted image saved to `output/images/{paper_id}/fig_N.png` with a `fig_N_summary.json` sidecar containing the VLM output, diagram type, inference time, and trace_id.

4. **Docker-everywhere**: All 11 services run in Docker. No host Python environment needed (host has Python 3.6 which is too old for modern ML packages).

---

## Directory Layout

```
bigdata_project/
├── docker-compose.yml          # Infrastructure: Kafka, Milvus, Spark, vision-server
├── docker-compose.agents.yml   # Agent services (router/vision/etc.)
├── Makefile                    # Convenience targets
├── pyproject.toml, .env
│
├── dockerfiles/
│   ├── Dockerfile.agent-base   # Python 3.10 for the Python agents
│   ├── Dockerfile.spark-agent  # PySpark image
│   ├── Dockerfile.test         # Test runner (also used as agent runtime)
│   └── Dockerfile.vision-server
│
├── config/settings.yaml
│
├── src/
│   ├── common/                 # Shared libs (Kafka, Milvus, embeddings, schemas)
│   ├── fetcher_agent/          # Polls arXiv API
│   ├── router_agent/           # Parses PDFs with PyMuPDF → images + text
│   ├── vision_agent/           # THE CENTERPIECE — LLM summarization + Milvus
│   ├── data_eng_agent/         # Spark Structured Streaming version
│   └── auditor_agent/          # FastAPI Q&A endpoint + RAGAS
│
├── scripts/
│   ├── bulk_download.py        # Download 30k PDFs from arXiv via OAI-PMH
│   ├── ingest_dataset.py       # Push papers into Kafka from disk
│   ├── ingest_next_batch.py    # Skip + count version with manifest
│   ├── run_text_consumer.py    # Lightweight non-Spark text chunker
│   ├── summarize_all_images.py # Generate images_digest.md
│   ├── create_milvus_collections.py
│   ├── health_check.py
│   └── seed_test_image.py
│
├── tests/                      # 32 unit tests
│
├── data/
│   ├── metadata.jsonl          # 30,000 arXiv records
│   ├── pdfs/                   # 29,698 PDFs (58 GB)
│   └── ingest_manifest_*.jsonl # Records which papers were pushed to Kafka
│
├── output/
│   ├── images/{paper_id}/      # Every extracted figure + VLM sidecar
│   │   ├── fig_1.png
│   │   ├── fig_1_summary.json
│   │   └── ...
│   └── images_digest.md        # Human-readable digest of all summaries
│
└── logs/                       # Per-agent structured logs
```

---

## Working Over SSH — Everything Runs Detached

**The whole pipeline runs as Docker containers** that keep executing regardless of your SSH session. You can disconnect and reconnect — nothing stops.

### Check what's running
```bash
docker ps --format "table {{.Names}}\t{{.Status}}"
```

Expected infrastructure (always should be up):
- `zookeeper`, `kafka` — messaging
- `milvus-standalone`, `milvus-etcd`, `milvus-minio` — vector DB
- `spark-master`, `spark-worker` — Spark cluster
- `vision-server` — Qwen2.5-3B via llama.cpp

Agents (started on demand for batches):
- `router-agent-batch` — parses PDFs from Kafka
- `vision-agent-batch` — summarizes images with LLM
- `text-consumer` — chunks + embeds text for Milvus

### Monitor progress from a fresh SSH session
```bash
# Quick status one-liner
docker logs router-agent-batch 2>&1 | grep "Stats:" | tail -1
docker logs vision-agent-batch 2>&1 | grep "Stats:" | tail -1
docker logs text-consumer 2>&1 | grep "Processed\|chunks" | tail -1

# Count outputs
find output/images -name '*_summary.json' | wc -l    # VLM summaries written
find output/images -mindepth 2 -maxdepth 2 -type d | wc -l  # papers processed

# Kafka lag (how much work remains)
docker exec kafka /opt/kafka/bin/kafka-consumer-groups.sh \
  --bootstrap-server kafka:9092 --all-groups --describe 2>&1 | grep -E "GROUP|lag"
```

### Live-tail an agent
```bash
docker logs -f vision-agent-batch
```

### Stop/start agents
```bash
docker stop router-agent-batch vision-agent-batch text-consumer
docker rm router-agent-batch vision-agent-batch text-consumer
# ...then re-run the `docker run -d` commands from "How to Process More Papers" below
```

---

## How to Process More Papers

The dataset has 29,698 PDFs on disk; ~500 have been ingested so far. To process more:

### 1. Ensure infrastructure is up
```bash
cd /home/nvidia/Desktop/bigdata_project
docker compose up -d
# wait ~30s for Milvus
```

### 2. Start the 3 agents (detached + auto-restart — SSH-safe and crash-safe)
Use `--restart unless-stopped` so agents auto-recover from crashes and host reboots.

```bash
docker run -d --privileged --restart unless-stopped \
  --network bigdata_project_default \
  --name router-agent-batch \
  -v $(pwd):/app -w /app \
  -e KAFKA_BOOTSTRAP_SERVERS=kafka:9092 \
  -e OUTPUT_DIR=/app/output/images -e LOG_DIR=/app/logs \
  rag-tests python3 -m src.router_agent.main

docker run -d --privileged --restart unless-stopped \
  --network bigdata_project_default \
  --name vision-agent-batch \
  -v $(pwd):/app -w /app \
  -e KAFKA_BOOTSTRAP_SERVERS=kafka:9092 \
  -e MILVUS_HOST=milvus-standalone \
  -e VISION_SERVER_URL=http://vision-server:8080 \
  -e OUTPUT_DIR=/app/output/images -e LOG_DIR=/app/logs \
  rag-tests python3 -m src.vision_agent.main

docker run -d --privileged --restart unless-stopped \
  --network bigdata_project_default \
  --name text-consumer \
  -v $(pwd):/app -w /app \
  -e KAFKA_BOOTSTRAP_SERVERS=kafka:9092 \
  -e MILVUS_HOST=milvus-standalone \
  -e OUTPUT_DIR=/app/output/images -e LOG_DIR=/app/logs \
  rag-tests python3 scripts/run_text_consumer.py
```

### 3. Ingest a batch (produces a manifest)
```bash
# Ingest papers 1498..2498 (1000 new papers), skipping already-processed ones
docker run --rm --privileged --network bigdata_project_default \
  -v $(pwd):/app -w /app \
  -e KAFKA_BOOTSTRAP_SERVERS=kafka:9092 \
  rag-tests python3 scripts/ingest_next_batch.py \
    --data-dir /app/data --skip 1498 --count 1000
```

The manifest is written to `data/ingest_manifest_<skip>_<end>.jsonl`, one paper per line. After processing, compare with the sidecar JSONs in `output/images/` to see which papers actually produced figures.

### 4. Watch progress without tying up your shell
```bash
watch -n 30 'echo "Images: $(find output/images -name \*_summary.json | wc -l)"; docker logs vision-agent-batch 2>&1 | grep Stats: | tail -1'
```

Throughput on this Jetson: **~7 images/minute** (Qwen2.5-3B at 9s/image). 2000 images ≈ 5 hours of GPU time.

---

## Which Papers Were Used (Tracking Manifest)

Every ingest batch writes a manifest to `data/ingest_manifest_<skip>_<end>.jsonl`. To generate a complete manifest of every paper that has produced figures in `output/images/`:

```bash
# List all processed papers (have at least one figure)
find output/images -mindepth 2 -maxdepth 2 -type d | sed 's|output/images/||' | sort > output/papers_processed.txt

# Join with metadata to get titles
docker run --rm --privileged --network bigdata_project_default \
  -v $(pwd):/app -w /app rag-tests python3 -c "
import json
with open('/app/data/metadata.jsonl') as f:
    meta = {json.loads(l)['paper_id']: json.loads(l) for l in f}
with open('/app/output/papers_processed.txt') as f:
    ids = [l.strip() for l in f]
with open('/app/output/papers_manifest.md', 'w') as f:
    f.write('# Papers Processed\n\n')
    f.write(f'Total: {len(ids)}\n\n')
    for pid in ids:
        m = meta.get(pid, {})
        n_figs = len([p for p in __import__('pathlib').Path(f'/app/output/images/{pid}').glob('*.png')])
        f.write(f'- **{pid}** ({n_figs} figures) — {m.get(\"title\", \"?\")}\n')
print('Wrote output/papers_manifest.md')
"
```

This produces `output/papers_manifest.md` listing every paper ID used, its title, and how many figures were extracted.

---

## How to Query the System (Q&A)

### Start the Auditor Agent (FastAPI)
```bash
docker run -d --privileged --network bigdata_project_default \
  --name auditor-agent \
  -v $(pwd):/app -w /app \
  -p 8000:8000 \
  -e KAFKA_BOOTSTRAP_SERVERS=kafka:9092 \
  -e MILVUS_HOST=milvus-standalone \
  -e OUTPUT_DIR=/app/output/images -e LOG_DIR=/app/logs \
  rag-tests python3 -m src.auditor_agent.main
```

### Ask a question
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What neural network architectures are used for image classification?","top_k":5}' \
  | python3 -m json.tool
```

The response includes:
- `answer` — synthesized from retrieved chunks
- `sources` — paper IDs + whether it came from text or visual-summary
- `evaluation` — RAGAS faithfulness + relevancy scores
- `warnings` — low-confidence flags + unverified citations

---

## Inspecting Stored Data

### Milvus collection sizes
```bash
docker run --rm --privileged --network bigdata_project_default rag-tests python3 -c "
from pymilvus import connections, Collection, utility
connections.connect(host='milvus-standalone', port=19530)
for name in utility.list_collections():
    c = Collection(name); c.load()
    print(f'{name}: {c.num_entities} records')
"
```

### Kafka topic depths
```bash
docker exec kafka /opt/kafka/bin/kafka-run-class.sh kafka.tools.GetOffsetShell \
  --broker-list kafka:9092 --topic raw-papers
docker exec kafka /opt/kafka/bin/kafka-run-class.sh kafka.tools.GetOffsetShell \
  --broker-list kafka:9092 --topic visual-assets
docker exec kafka /opt/kafka/bin/kafka-run-class.sh kafka.tools.GetOffsetShell \
  --broker-list kafka:9092 --topic text-blocks
```

### Browse the image digest
```bash
less output/images_digest.md   # 435 KB markdown with every figure + summary
```

### Check one image's VLM output
```bash
cat output/images/cs/0001024/fig_1_summary.json
```

---

## Running Tests

```bash
docker run --rm rag-tests python3 -m pytest tests/ -v
```

Expected: **32 passed, 1 skipped** (the skipped one is a FastAPI TestClient issue in the limited Jetson thread pool).

---

## Known Issues / Future Work

1. **Pixtral-12B vision model disabled** — the on-disk Pixtral GGUF requires newer llama.cpp than the Jetson's `llm-server` image supports. Fix: rebuild llama.cpp in a container with CUDA 11+ (requires newer base image like `nvcr.io/nvidia/l4t-base:r35.*`) or use llama-cpp-python[server] built fresh. Once swapped in, the Vision Agent auto-detects vision capability and sends images directly.

2. **Caption length truncation** — some PyMuPDF-extracted captions exceed Milvus's 2048-char field limit (observed 3 failures on long multi-paragraph figure legends). **Already fixed** in `src/vision_agent/main.py` (truncates to schema limits).

3. **~55% of images classified as "other"** — many are equations or small crop-outs. A better caption-association heuristic in `pdf_parser.py` (or using layout-aware PDF parsing) would reduce this.

4. **Spark agent not used in production** — the `src/data_eng_agent/main.py` Spark Structured Streaming implementation works but adds complexity. The `scripts/run_text_consumer.py` does the same job without Spark overhead. Keep Spark for true big-data scale.

5. **No auth on the Auditor Agent** — FastAPI is wide open on port 8000. Add API keys before exposing publicly.

6. **Ingest to full dataset** — only 1,498 of 29,698 papers have been pushed through the pipeline. At ~7 images/minute, processing all figures from all 29k papers would take ~100+ hours.

---

## Daily Operation Cheat Sheet

| Task | Command |
|------|---------|
| See service status | `docker ps` |
| Stop everything | `docker compose down` |
| Start everything | `docker compose up -d` |
| Run agents | See "How to Process More Papers" |
| Tail vision agent | `docker logs -f vision-agent-batch` |
| Count images | `find output/images -name '*_summary.json' \| wc -l` |
| Query Q&A | `curl -X POST http://localhost:8000/query -d ...` |
| Check Milvus | Python one-liner in "Inspecting Stored Data" |
| Run tests | `docker run --rm rag-tests python3 -m pytest tests/ -v` |
| Regenerate digest | `python3 scripts/summarize_all_images.py` |

---

## Files You'll Probably Want to Look At

- `output/images_digest.md` — every processed figure's caption + VLM summary in markdown
- `output/images/{paper_id}/fig_N.png` — the source image for any figure
- `output/images/{paper_id}/fig_N_summary.json` — that figure's LLM analysis
- `data/metadata.jsonl` — all 30,000 arXiv records (title, abstract, categories, pdf_url)
- `data/ingest_manifest_*.jsonl` — which papers were pushed to Kafka in each batch
- `logs/vision.log`, `logs/router.log` — agent-specific logs (mounted from containers)
