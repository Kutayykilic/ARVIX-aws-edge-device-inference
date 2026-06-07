# One-Shot AWS Demo

This deploys the existing Milvus + auditor stack to a single AWS EC2 spot instance
so you can run the whole thing end to end on the full 10k-paper corpus.

It's deliberately simple: shell scripts, one instance, no managed services.
For the larger architecture, see `docs/aws-architecture.md`.

## What gets deployed

```
EC2 c5.2xlarge spot (us-east-1)
├── Milvus standalone (with the 10k-paper corpus restored from S3)
└── auditor-agent  (FastAPI on :8000)
```

Public endpoint: `http://<public-ip>:8000/`

## Cost

- ~$0.10/hr spot instance
- S3 storage: ~7 GB × $0.025/GB-mo = $0.18/mo
- One-time upload + download: rounding error

A 2-hour demo costs ~$0.40 total.

## Prerequisites

- AWS CLI configured (`aws sts get-caller-identity` works)
- Region: us-east-1
- Permissions: EC2, S3, IAM (PowerUserAccess covers it)
- Local Milvus stack running with the corpus loaded (we snapshot it)

## Usage

```bash
# 1. Build snapshot from local Milvus volumes (done already by Claude)
#    Produces: aws/snapshot/milvus-snapshot.tar.gz

# 2. Launch
./aws/launch.sh

# 3. Wait ~5-10 min for bootstrap. Watch logs:
ssh -i aws/rag-demo-key ec2-user@<public-ip> 'sudo tail -f /var/log/rag-bootstrap.log'

# 4. Open the UI in your browser:
open http://<public-ip>:8000

# 5. When done:
./aws/teardown.sh
```

## What survives teardown

- The S3 bucket and its snapshot (~$0.20/mo idle)
- The local `aws/rag-demo-key` SSH key
- Your local Milvus on Jetson — untouched

## What does NOT work in this demo

- `/images/...` endpoint returns 404 (PNGs not uploaded; 2.6 GB skipped for speed)
- Live ingestion (no Kafka, no fetcher/router/data-eng/vision agents)
- Synthesized answers (no GPU, no LLM at query time)

The demo proves retrieval works end-to-end on AWS. Everything else is in the
architecture doc.
