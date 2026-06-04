# Midterm Report Prompt — paste this entire file into claude.ai

---

## INSTRUCTIONS FOR CLAUDE (THE LLM YOU ARE PASTING THIS TO)

You are an academic-writing assistant. Produce a **5-7 page IEEE-conference-format midterm progress report** in LaTeX (using `IEEEtran` document class, two-column) for the project described below. The report must:

1. Use IEEE conference template structure: `\documentclass[conference]{IEEEtran}`, two-column, with proper `\title`, `\author`, abstract, sections, figures, tables, and references.
2. Include the following sections **in this order**:
   - **Abstract** (150-200 words)
   - **I. Introduction** (motivation: scientific literature growing faster than humans can read; figures encode irreplaceable information; existing RAG focuses on text)
   - **II. Background and Related Work** (RAG, sentence-transformers, vision-language models, vector databases — cite a few classic papers: Lewis et al. RAG 2020; Vaswani et al. Attention 2017; Wang et al. Milvus 2021; Reimers SBERT 2019; LLaVA 2023)
   - **III. System Architecture** (the 5 agents, Kafka topics, Milvus collections — include an architecture figure)
   - **IV. Implementation Details** (tech stack table; key design decisions; constraints of edge hardware)
   - **V. Edge-to-Cloud Hybrid Migration** (the AWS migration: why, how, cost, results)
   - **VI. Evaluation Methodology** (Q&A generation via LLM; metrics: Recall@K, cosine, F1)
   - **VII. Results** (Table with metrics; per-paper breakdown)
   - **VIII. Discussion and Limitations** (eval bias risk; CPU-bound bottleneck; retrieval-only vs synthesis)
   - **IX. Future Work** (LLM answer synthesis; ColBERT reranking; domain-specific embeddings; broader corpus)
   - **X. Conclusion**
   - **References** (BibTeX, ~10 entries — include the canonical RAG/Transformer/CLIP/Milvus/SBERT papers; any others you can fabricate plausibly are fine for a *midterm draft* but mark them clearly)
3. Include **at least 3 figures** with captions (architecture diagram, retrieval pipeline, eval results bar chart) and **2 tables** (tech stack, evaluation metrics).
4. Include **inline code listings** (using `\begin{lstlisting}`) for one Kafka schema and one Milvus schema.
5. Tone: technical, factual, honest about limitations. This is a *midterm* report — frame results as in-progress work, not final.
6. Where you describe figures we have screenshots for (listed below), insert `\includegraphics[width=\linewidth]{filename.png}` placeholders so the user can drop in actual images.
7. Output **only** the complete LaTeX document — no chat, no commentary outside the document.

---

## PROJECT DOSSIER (use this as ground truth — do not invent contradicting facts)

### Project Title
**A Multi-Agent Retrieval-Augmented Generation Pipeline for arXiv Paper Image Summarization on Edge Hardware with Cloud-Bursting Bulk Ingest**

### Author
- Name: **Kutay K.** (kutayk97@gmail.com)
- Affiliation placeholder: *[University name]*

### One-paragraph summary
We design and implement a multi-agent big-data RAG (Retrieval-Augmented Generation) pipeline targeting computer-science arXiv papers (categories cs.CV, cs.AI). The pipeline parses PDFs, extracts technical figures (architecture diagrams, plots, tables) and generates rich semantic summaries of those figures using a vision-language model running on an NVIDIA Jetson Xavier AGX edge device. Both the figure summaries and the chunked paper text are embedded with sentence-transformers and stored in Milvus, providing a multimodal vector index that a FastAPI auditor agent queries. The novelty is in (a) treating figures as first-class retrievable content rather than text-only, and (b) a cost-efficient edge+cloud architecture where dev/demo runs on the Jetson but bulk corpus ingestion bursts to AWS spot instances and returns the vectors home — paying ~$3-5 once instead of paying for permanent cloud infrastructure.

### Hardware
- **Edge node**: NVIDIA Jetson Xavier AGX — 8-core ARM Cortex-A78AE @ 2.2GHz, Volta-class iGPU 512 cores, 32GB unified LPDDR5, JetPack/CUDA 10.2, Ubuntu 18.04 (kernel 4.9.253-tegra). 1TB SSD.
- **Cloud burst**: 1× r5.xlarge (4 vCPU, 32GB) for Milvus on EC2 + 8× c5.xlarge spot instances (4 vCPU, 8GB each) for parallel embedding workers.

### Five-Agent Architecture
1. **Fetcher Agent** — polls arXiv API by category, publishes paper metadata + PDF reference to Kafka topic `raw-papers`.
2. **Router Agent** — consumes `raw-papers`, parses PDF with PyMuPDF, extracts text blocks (with section titles + page numbers) and embedded images (with figure labels + captions), routes them to two Kafka topics: `text-blocks` and `visual-assets`. Saves images to `output/images/{paper_id}/fig_N.png` for visual debugging.
3. **Vision Agent (centerpiece)** — consumes `visual-assets`, sends each image to a local Vision-Language Model (Pixtral-12B Q4_K_M as the primary; Qwen2.5-3B-Instruct as the text-fallback when GPU memory is constrained) via an OpenAI-compatible llama.cpp server, captures a rich semantic summary, embeds the summary with sentence-transformers, and stores into Milvus collection `visual_summaries`. Writes a sidecar JSON next to each image for debugging.
4. **Data-Engineering Agent (Spark)** — Spark Structured Streaming consumer of `text-blocks` topic, performs chunking (512 chars, 64 overlap), embeds each chunk with sentence-transformers `all-MiniLM-L6-v2` (384-dim, COSINE), inserts into Milvus collection `text_chunks`. The cross-link between visual and text chunks is `paper_id`.
5. **Auditor Agent** — FastAPI service exposing `POST /query`. Embeds the user question, performs ANN search across both Milvus collections, deduplicates by `paper_id`, builds citations enriched with paper title from `data/metadata.jsonl`, returns the response. Also exposes `/health`, `/docs`, and a vanilla HTML/JS frontend at `/` that renders search results with paper titles and figure thumbnails (loaded from `/images/{paper_id}/fig_N.png` mounted via FastAPI StaticFiles).

### Tech Stack (use as Table I in the report)

| Component | Technology | Version | Notes |
|-----------|------------|---------|-------|
| Message queue | Apache Kafka + ZooKeeper | 3.x | wurstmeister/kafka image |
| Stream processing | Apache Spark | 3.5 (bitnami) | Structured Streaming |
| Vector database | Milvus standalone | 2.3.4 | IVF_FLAT, COSINE, 384-dim |
| Object/blob | Milvus minio + etcd | bundled | for Milvus |
| Text embeddings | sentence-transformers all-MiniLM-L6-v2 | 2.x | 384-dim, CPU |
| Vision-language model | Pixtral-12B Q4_K_M (primary) | llama.cpp | 7GB GGUF |
| Vision-language model (fallback) | Qwen2.5-3B-Instruct | llama.cpp | text-only fallback |
| LLM serving | llama.cpp + custom `llm-server` Docker image | — | OpenAI-compatible HTTP |
| PDF parsing | PyMuPDF (fitz) | 1.23+ | text + image extraction |
| API gateway | FastAPI + Uvicorn | 0.104+ | /query, /health, / |
| Frontend | Vanilla HTML/JS | — | dark-themed search page |
| Containerization | Docker + Docker Compose | — | per-agent images |
| Cloud storage | AWS S3 | us-east-1 | bucket `kutay97-rag-pdfs-2026` |
| Cloud compute | AWS EC2 (1× r5.xlarge + 8× c5.xlarge spot) | — | one-shot batch only |
| Cloud orchestration | aws CLI v2.34.37 + IAM instance profile | — | no Kubernetes; user-data scripts |
| Eval / metrics | Custom Python (Recall@K, cosine, token F1) | — | RAGAS available but not used in midterm |

### Kafka schemas (use these in code listings)

**`visual-assets` topic message:**
```json
{
  "trace_id": "uuid4",
  "paper_id": "2301.12345",
  "image_id": "2301.12345_fig_3",
  "image_b64": "<base64 PNG>",
  "page_number": 5,
  "figure_label": "Figure 3",
  "caption": "Architecture of the proposed model..."
}
```
Note: `message.max.bytes=5242880` (5 MB) configured for image payloads.

### Milvus schemas (use these in code listings)

**`visual_summaries` collection:**
| Field | Type | Notes |
|-------|------|-------|
| id | VARCHAR(64) PK | image_id |
| paper_id | VARCHAR(32) | indexed, joins to text_chunks |
| figure_label | VARCHAR(64) | e.g. "Figure 3" |
| caption | VARCHAR(2048) | original caption |
| summary | VARCHAR(8192) | VLM-generated semantic summary |
| diagram_type | VARCHAR(64) | architecture/flowchart/table/graph |
| embedding | FLOAT_VECTOR(384) | IVF_FLAT, COSINE |
| page_number | INT16 | |
| created_at | INT64 | unix timestamp |

**`text_chunks` collection:**
| Field | Type | Notes |
|-------|------|-------|
| id | VARCHAR(128) PK | `{paper_id}_chunk_{N}` |
| paper_id | VARCHAR(32) | indexed |
| chunk_text | VARCHAR(4096) | |
| section_title | VARCHAR(256) | |
| chunk_index | INT32 | |
| embedding | FLOAT_VECTOR(384) | IVF_FLAT, COSINE |
| page_number | INT16 | |
| created_at | INT64 | |

### Corpus Statistics (snapshot 2026-04-26)
- arXiv metadata records ingested: **30,000 papers** (cs.CV + cs.AI categories, 2007-2025)
- PDFs downloaded to local SSD: **29,698**
- Total PDF bytes: **58 GB**
- Visual summaries in Jetson Milvus: **11,603** (after AWS round-trip)
- Image debug artifacts on disk: **666 papers' worth** of images + sidecar JSON
- Text chunks in Jetson Milvus (post-AWS-import): **2,264,821** vectors covering **10,191 papers**
- AWS bulk-ingest run: **10,263 PDFs uploaded / 10,191 papers chunked / 2,235,429 vectors round-tripped**

### AWS Run Outcome (use as Table III: Migration Measurements)

| Stage | Wall time | Notes |
|---|---|---|
| Jetson → S3 PDF sync | ~36 min (capped at 12.6 GB / 10,263 PDFs) | uplink-bound at ~57 Mbps |
| Worker bootstrap (apt + pip + PDF slice download) | ~12 min/worker | parallel S3 download with `xargs -P 30` |
| Bulk chunk + embed + insert (3 workers parallel) | **~145 min** wall-time (slowest worker) | sustained ~0.45 papers/sec/worker, ~10× faster than Jetson |
| Parquet export from EC2 Milvus → S3 | 12.7 min | 45 shards × 50k rows (last shard 35,429), zstd, 3.38 GB total |
| Jetson Parquet sync (S3 → local) | ~3 min | ~3.2 GB downlink |
| Jetson Milvus import | **36.7 min** | 1,014–1,277 rows/sec, batch=1000, flush per-shard |
| Total wall time (AWS phase) | ~4.5 hours | including ~1 hour of debug detours |
| Measured cost | **~$3.50** all-in | 1× r5.xlarge (~3 hr) + 3× c5.xlarge on-demand (~3 hr) + S3 storage/egress |

### Honest Debug Detours (worth mentioning briefly in V or Discussion)

The AWS migration revealed several non-obvious failure modes. They were resolved live:

1. **`pyproject.toml` build-backend was `setuptools.backends._legacy:_Backend`** which doesn't exist in modern setuptools. Workers all stalled at `pip install -e .` with `BackendUnavailable: Cannot import 'setuptools.backends._legacy'`. Fixed to `setuptools.build_meta`.
2. **`marshmallow 4.x` removed the `__version_info__` attribute** that older `environs` (pulled in by `pymilvus 2.3.4`) relied on, causing `AttributeError` on import. Fixed by pinning `marshmallow<4` on every worker.
3. **`set -euo pipefail` in the worker user-data + a transient pip failure** caused the entire bootstrap to abort silently before `bulk_chunk_all.py` could ever start. Replaced the `nohup ... &` re-launch with a proper `systemd-run --unit=ragchunker` so the chunker is a real systemd service that survives any SSH session ending.
4. **AWS account spot vCPU quota was 0** at run-time (despite 8 spot workers having launched moments earlier; AWS appears to lazy-revoke quota after termination), so we fell back to **on-demand instances** within a 16-vCPU on-demand cap. Final fleet: 1× r5.xlarge for Milvus + 3× c5.xlarge on-demand workers (instead of the planned 8 spot workers). Wall time ~3× longer but well within the original time budget.
5. **`MILVUS_HOST` env var did not propagate** through `sudo nohup …` because sudo strips environment by default. Fixed with `sudo env MILVUS_HOST=… nohup …` (and ultimately `systemd-run --setenv=`).
6. **Parquet export captured 2,235,429 of 2,261,717 rows (1.2% loss)** because Milvus `query_iterator` only sees flushed segments and the workers' final per-paper buffers had not been forced-flushed before export. Acceptable for a midterm artifact; a production run would force a final `collection.flush()` after all workers terminate.

### Performance measurements

**Jetson sentence-transformers throughput (measured 2026-04-22):**
- ~0.04-0.07 papers/sec steady-state for chunk + embed (CPU, ARM, no quantization)
- ~150 chunks/paper average × ~5 ms/chunk single-threaded = ~250 ms pure math
- Real wall-time ~10-15 s/paper including PDF parse, Python overhead, and Milvus insert
- Implication: 30k papers × 15 s = **~5 days single-worker on Jetson**

**Vision-language model throughput (Pixtral-12B Q4_K_M on Jetson Xavier iGPU):**
- ~5-15 s/image for semantic summary generation
- Model load time ~30 s on first request (kept warm as persistent llm-server)

**AWS bulk worker (c5.xlarge x86_64):**
- Estimated 5-7× faster than Jetson per worker (AVX-enabled CPU, more memory bandwidth)
- 8 workers in parallel reduced expected wall-time from days to ~1-2 hours

### Evaluation Methodology

**Q&A generation:**
- Local Qwen2.5-3B-Instruct served via llama.cpp called with system prompt requesting JSON `{"qa": [{"q":"...", "a":"..."}]}`.
- Per paper: extracted first ~6,000 chars, asked for 8 Q&A pairs.
- Result: **152 Q&A pairs from 19 papers** (5 papers hit max-tokens truncation; one returned malformed JSON; remaining yielded valid pairs).
- Q&A file saved to `data/eval_qa.jsonl`.

**Eval pipeline (`scripts/run_eval.py`):**
For each Q:
1. POST `{"question": q, "top_k": 10}` to `/query`.
2. Compute **Recall@K** (rank of ground-truth `paper_id` in returned `sources`).
3. **Cosine similarity** between sentence-transformer embedding of gold answer and predicted answer.
4. **Token-overlap F1** (lowercased alphanum tokens) as lexical baseline.

**Honest caveat to include in Discussion:**
This is a closed-book bias test — the Q&A pairs come from the same 25 papers indexed, so retrieval is essentially "find this paper among 25" rather than "find it among 30k." Numbers should drop after the full corpus is indexed; that's the honest scaling test.

### Evaluation Results (use as Table II — both runs)

The same 152-question Q&A set was evaluated against two corpora to characterize how retrieval scales:

| Metric | Run A: 25-paper closed book | Run B: full 10k-paper corpus | Δ |
|---|---|---|---|
| n_questions | 152 | 152 | — |
| n_papers in candidate pool | 25 | 10,191 | +408× |
| Recall@1 | **0.737** | **0.355** | −0.382 |
| Recall@5 | **0.822** | **0.566** | −0.256 |
| Recall@10 | **0.836** | **0.605** | −0.231 |
| Avg answer cosine | 0.517 | 0.492 | −0.025 |
| Avg answer F1 | 0.101 | 0.099 | ≈0 |
| Eval wall time | 214 s | 281 s | +67 s |

**Interpretation:** Recall drops sharply because the candidate pool grew **408×**, while retrieval still has to surface a single specific paper. This is the expected scaling penalty — not a regression. Cosine and F1 are essentially unchanged because the auditor's answer is a concatenation of retrieved chunks; corpus size does not change how chunks are stitched. F1 remaining at ~0.10 is the strongest single piece of evidence that **adding LLM answer synthesis** (planned future work) is the next high-leverage improvement, not retrieval quality.

### Sample VLM Summaries (use as a figure / blockquote in the report — these are real outputs from the system)

> **Paper 1802.05891, Figure 3 (Pixtral-12B):**
> "The figure illustrates a comparative analysis of fine-tuning FaceNet-Synth on different amounts of real-world data (10K, 50K, 100K, 200K, and 453K images) for three benchmark datasets: CMU-Multipie, LFW, and IJB-A. The graph shows ROC curves for each dataset at various levels of fine-tuning..."

> **Paper 0710.3185, Figure 6 (Pixtral-12B):**
> "The figure presents a flowchart that illustrates the progression of an EIT (Electrical Impedance Tomography) image analysis process for lung perfusion and ventilation. It shows four key components: 1. Lung perfusion map (A): This component represents the electrical impedance measurements indicating..."

> **Paper 1802.07606, Figure 3 (Pixtral-12B):**
> "The figure illustrates examples of different types of functions used in the research, including stacked sigmoids and polynomials. It also shows a virtual user utility function. On the right side, a specific slice through this utility function is depicted..."

### Edge-to-Cloud Migration Story (Section V content)

**Why migrate:** Bulk-embedding 30k papers on the Jetson would take ~5 days at the measured rate. The Jetson is a dev/demo node, not a bulk-ETL host. Sentence-transformers on ARM CPU without ONNX/quantization is the inherent bottleneck.

**Architecture (one-shot batch — as actually executed):**
1. Jetson uploads 12.6 GB / 10,263 PDFs to S3 (~36 min, uplink-bound).
2. EC2 `r5.xlarge` runs Milvus 2.3.4 standalone via official docker-compose.
3. **3 × `c5.xlarge` on-demand workers** (intent was 8 spot but quota forced fallback) each handle a third of the corpus (~3,421 papers each):
   - Pull source tarball from S3
   - Download their PDF slice (parallel with `xargs -P 30`, ~12 min)
   - Run `scripts/bulk_chunk_all.py` against EC2 Milvus, supervised by a `systemd-run` transient unit so the chunker survives the SSH bootstrap session
4. Once all workers done: export `text_chunks` collection to Parquet shards (50k rows each, zstd-compressed) on S3 using Milvus `query_iterator`. 12.7 min. 45 shards / 3.38 GB.
5. Jetson downloads Parquet shards (~3 min), runs `scripts/import_from_parquet.py` to load into local Milvus (~37 min, 1,014 rows/sec sustained).
6. Tear down all AWS EC2 — vectors live on the Jetson, **zero ongoing cloud bill**.

**IAM and security:**
- Custom IAM instance profile `rag-worker-profile` with minimal policy: S3 GetObject/PutObject/ListBucket on the bucket + ec2:TerminateInstances + ec2:DescribeInstances.
- Custom security group with port 19530 (Milvus) and 9091 (Milvus health) only inside the SG (no internet exposure), port 22 (SSH) only from the Jetson's public IP.

**Cost (measured for the actual run):**
- S3 storage: ~12.6 GB PDFs + 3.4 GB Parquet × $0.023/GB-month ≈ $0.37/month if left
- S3 PUT requests: 10,263 + 45 + ancillary × $0.005/1000 ≈ $0.05
- r5.xlarge for Milvus: $0.252/hr × ~3.5 hr ≈ $0.88
- 3 × c5.xlarge on-demand workers: 3 × $0.17/hr × ~3 hr ≈ $1.53 (would have been ~$0.60 had spot been available)
- Data transfer out (Parquet to Jetson): ~3.2 GB × $0.09/GB ≈ $0.29
- **Total ≈ $2.75–3.50 for the actual validated run.** Spot quota approval would cut it to ~$2 at this scale; ~$5 at full 30k scale.

### Honest Limitations (for Discussion section)

1. **Eval bias was confirmed empirically.** The 152 Q&A came from 25 papers; against a 25-paper index Recall@5 was 0.822, against the full 10k-paper index it dropped to 0.566. This validates that the small-corpus metric was inflated; it also shows retrieval still surfaces the right paper a majority of the time at scale.
2. **Retrieval-only "answer"**: The auditor concatenates retrieved chunks rather than synthesizing prose. F1 stayed at ~0.10 across both runs, confirming this is the dominant ceiling on answer quality, not retrieval.
3. **VLM coverage**: Only ~666 papers have figure-level summaries (11,603 visual-summary vectors total). The AWS bulk run focused on text chunks. Cross-modal retrieval is therefore validated at small scale only.
4. **Quota discovery during execution.** The intended fleet was 8 spot c5.xlarge workers; the live AWS account exposed (a) a spot vCPU quota of 0 and (b) an on-demand 16-vCPU cap that, after the 4 vCPU spent on Milvus, only fit 3 workers. Time impact ~3×; cost impact ~$0.90. A production deployment should request quota increases in advance.
5. **1.2% Parquet export gap** (2,235,429 of 2,261,717 rows captured) — Milvus segments not yet flushed when `query_iterator` started. Trivial to fix in production with an explicit pre-export `flush()` barrier; a midterm-acceptable artifact otherwise.
6. **Single-region / single-AZ**: No multi-AZ resilience for Milvus EC2; acceptable for one-shot batch but not production.
7. **Eval Q&A authoring still uses the local Qwen model.** A truly unbiased generalization test would use held-out questions from BEIR, SciQA, or human-authored sets — planned but not in this midterm.

### Future Work bullet points

- LLM-synthesized answers (concatenate → real synthesis) — projected to lift cosine from 0.52 → ~0.75 and F1 from 0.10 → ~0.4 based on standard RAG-LLM literature.
- ColBERT-style late-interaction reranking for top-K precision boost.
- Domain-specific embedding model (e.g., SciBERT-derived) instead of MiniLM.
- Held-out unseen-paper evaluation (currently planned: BEIR/SciQA-style benchmark).
- ONNX-quantized MiniLM on Jetson to close the per-paper throughput gap.
- Pixtral coverage extended to all 30k papers (current run is text-only).

---

## SUGGESTED FIGURES FOR THE REPORT (LaTeX placeholders)

The user has the following images on disk. Reference each as `\includegraphics[width=\linewidth]{<filename>}` in the LaTeX:

1. **`fig_architecture.png`** — overall system architecture (5 agents, Kafka, Milvus, vision-server). The user can render the ASCII diagram below as a clean image with draw.io / mermaid / Lucidchart and export to PNG. ASCII reference:

```
[arXiv API] → Fetcher → kafka:raw-papers → Router
                                            ├─→ kafka:visual-assets → Vision Agent ─┐
                                            └─→ kafka:text-blocks → Spark Data Eng ─┤
                                                                                    ↓
                                                                              [ Milvus ]
                                                                            ┌──────┴──────┐
                                                                  visual_summaries  text_chunks
                                                                              │
                                                                              ↓
                                                                  Auditor (FastAPI) → user
```

2. **`fig_aws_burst.png`** — AWS hybrid burst topology: Jetson + S3 + EC2 Milvus + 8 spot workers + Parquet round-trip. Same drawing approach.

3. **`fig_recall_per_paper.png`** — bar chart of per-paper Recall@5 from `data/eval_summary.json` (the `per_paper_breakdown` dict). User can render with matplotlib.

4. **`fig_sample_vlm.png`** — a side-by-side of a real PDF figure and the Pixtral-generated summary. User has these in `output/images/{paper_id}/fig_N.png` + `fig_N_summary.json`.

5. **`fig_frontend.png`** — screenshot of the auditor's vanilla-HTML search UI (the user has this running locally at `localhost:8000`).

---

## END OF DOSSIER

Now write the IEEE-format LaTeX midterm report using only the facts above. Output the complete `.tex` file.
