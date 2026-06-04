# Moving the Bulk Ingest to AWS

## Goal

Move only the **one-shot bulk embedding job** to AWS. The Jetson stays as the query/inference node — it ends up with all ~4.5M vectors stored in its local Milvus after you sync them back.

**Target cost: ~$5 total, one-time.** Everything torn down at the end.

## Architecture

```
 ┌─────────────┐         upload 58GB         ┌─────────────┐
 │   Jetson    ├────────  once  ────────────►│   S3 bucket │
 │  (your PC)  │                              │  rag-pdfs   │
 └──────┬──────┘                              └──────┬──────┘
        │                                            │ read
        │                                            ▼
        │                               ┌────────────────────────┐
        │                               │  EC2 Spot c5.xlarge ×8 │
        │                               │  (bulk-chunk workers)  │
        │                               └────────────┬───────────┘
        │                                            │ insert
        │                                            ▼
        │                               ┌────────────────────────┐
        │                               │  EC2 Milvus r5.xlarge  │
        │                               │   (ephemeral)          │
        │                               └────────────┬───────────┘
        │ 3) sync back as Parquet                    │
        │                                            │
        └────────────────────────────────────────────┘
             (~2 GB → Jetson's local Milvus)
```

## Prerequisites

Run on your Jetson:

```bash
# AWS CLI v2 — install if you don't have it
curl "https://awscli.amazonaws.com/awscli-exe-linux-aarch64.zip" -o awscliv2.zip
unzip awscliv2.zip && sudo ./aws/install

# Log in
aws configure   # set region us-east-1, access key, secret
aws sts get-caller-identity   # should print your account + user
```

You'll need an IAM user with permissions: `AmazonS3FullAccess`, `AmazonEC2FullAccess`, `AmazonEC2ContainerRegistryFullAccess`. Or attach `PowerUserAccess` for simplicity.

---

## Step 1 — Create the S3 bucket and upload PDFs

```bash
# Bucket name must be globally unique
BUCKET="kutay-rag-pdfs-$(date +%s)"
REGION="us-east-1"

aws s3 mb "s3://${BUCKET}" --region "${REGION}"

# Upload PDFs + metadata (this is the long part — ~30 min on home internet)
aws s3 sync data/pdfs/ "s3://${BUCKET}/pdfs/" --storage-class STANDARD_IA
aws s3 cp data/metadata.jsonl "s3://${BUCKET}/metadata.jsonl"

# Verify
aws s3 ls "s3://${BUCKET}/pdfs/" --recursive --summarize | tail -3
# Expect: 29698 files, ~58 GB
```

**Alternative:** If upload is too slow, use `aws s3 sync` in parts overnight with `--exclude "*" --include "1802*"` style filters. The bulk ingest can start as soon as PDFs start landing.

---

## Step 2 — Push the worker image to ECR

```bash
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION="us-east-1"
REPO="rag-bulk"

aws ecr create-repository --repository-name $REPO --region $REGION
aws ecr get-login-password --region $REGION | \
  docker login --username AWS --password-stdin ${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com

# Your image is already built locally as rag-tests:latest
docker tag rag-tests:latest ${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${REPO}:latest
docker push ${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${REPO}:latest
```

Rough time: ~10 min depending on your upload speed. Image is ~2 GB.

---

## Step 3 — Launch ephemeral Milvus on EC2

You want x86 Milvus since the workers are x86. Milvus standalone's docker-compose works fine.

```bash
# Security group that allows:
#   - 19530 (Milvus gRPC) from within the VPC
#   - 22 (ssh) from your IP
MY_IP=$(curl -s https://checkip.amazonaws.com)

aws ec2 create-security-group --group-name rag-milvus-sg \
  --description "Ephemeral Milvus + workers"
SG=$(aws ec2 describe-security-groups --group-names rag-milvus-sg \
  --query 'SecurityGroups[0].GroupId' --output text)

aws ec2 authorize-security-group-ingress --group-id $SG \
  --protocol tcp --port 22 --cidr ${MY_IP}/32
aws ec2 authorize-security-group-ingress --group-id $SG \
  --protocol tcp --port 19530 --source-group $SG   # workers → Milvus

# SSH key
aws ec2 create-key-pair --key-name rag-bulk-key \
  --query 'KeyMaterial' --output text > ~/.ssh/rag-bulk-key.pem
chmod 400 ~/.ssh/rag-bulk-key.pem

# Launch Milvus host (r5.xlarge = 4 vCPU, 32 GiB RAM)
# Amazon Linux 2023 x86_64
AMI=$(aws ec2 describe-images --owners amazon \
  --filters 'Name=name,Values=al2023-ami-*-x86_64' \
            'Name=state,Values=available' \
  --query 'sort_by(Images, &CreationDate)[-1].ImageId' --output text)

MILVUS_ID=$(aws ec2 run-instances \
  --image-id $AMI --instance-type r5.xlarge \
  --key-name rag-bulk-key --security-group-ids $SG \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=100}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=rag-milvus}]' \
  --query 'Instances[0].InstanceId' --output text)

aws ec2 wait instance-running --instance-ids $MILVUS_ID
MILVUS_IP=$(aws ec2 describe-instances --instance-ids $MILVUS_ID \
  --query 'Reservations[0].Instances[0].PrivateIpAddress' --output text)
MILVUS_PUBLIC=$(aws ec2 describe-instances --instance-ids $MILVUS_ID \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

echo "Milvus instance: $MILVUS_ID, private $MILVUS_IP, public $MILVUS_PUBLIC"
```

Install Docker + Milvus on it:

```bash
ssh -i ~/.ssh/rag-bulk-key.pem ec2-user@$MILVUS_PUBLIC <<'EOF'
sudo dnf install -y docker
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user

# Use the official standalone embed script
curl -sfL https://raw.githubusercontent.com/milvus-io/milvus/v2.3.4/scripts/standalone_embed.sh \
  -o standalone_embed.sh
chmod +x standalone_embed.sh
sudo bash standalone_embed.sh start
EOF
```

Quick sanity check from the Milvus host:
```bash
ssh -i ~/.ssh/rag-bulk-key.pem ec2-user@$MILVUS_PUBLIC \
  'curl -sf localhost:9091/healthz && echo OK'
```

---

## Step 4 — Launch spot workers

Each worker pulls the ECR image, downloads its slice of PDFs from S3, chunks, embeds, inserts into the EC2 Milvus.

**Worker user-data script** (`worker_userdata.sh`):

```bash
cat > worker_userdata.sh <<'WORKER_EOF'
#!/bin/bash
set -xe
dnf install -y docker
systemctl enable --now docker

# Get worker-id from instance tag
WORKER_ID=$(aws ec2 describe-tags --region us-east-1 \
  --filters "Name=resource-id,Values=$(ec2-metadata --instance-id | cut -d' ' -f2)" \
            "Name=key,Values=WorkerID" \
  --query 'Tags[0].Value' --output text)
START=$(aws ec2 describe-tags --region us-east-1 \
  --filters "Name=resource-id,Values=$(ec2-metadata --instance-id | cut -d' ' -f2)" \
            "Name=key,Values=Start" \
  --query 'Tags[0].Value' --output text)
END=$(aws ec2 describe-tags --region us-east-1 \
  --filters "Name=resource-id,Values=$(ec2-metadata --instance-id | cut -d' ' -f2)" \
            "Name=key,Values=End" \
  --query 'Tags[0].Value' --output text)

# Mount S3 bucket as FUSE (or just aws s3 sync slice-by-slice)
mkdir -p /data/pdfs
aws s3 sync s3://BUCKET_NAME/pdfs/ /data/pdfs/ \
  --exclude "*" --include "*.pdf"  # adjust with --include to slice
aws s3 cp s3://BUCKET_NAME/metadata.jsonl /data/metadata.jsonl

# ECR login + run
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com

docker run --rm -v /data:/app/data \
  -e MILVUS_HOST=MILVUS_PRIVATE_IP \
  -e MILVUS_PORT=19530 \
  ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/rag-bulk:latest \
  python3 scripts/bulk_chunk_all.py --start $START --end $END --worker-id $WORKER_ID

# Shut yourself down when done
shutdown -h now
WORKER_EOF

# Template-fill
sed -i "s|BUCKET_NAME|${BUCKET}|g; s|ACCOUNT_ID|${ACCOUNT}|g; s|MILVUS_PRIVATE_IP|${MILVUS_IP}|g" \
  worker_userdata.sh
```

**Launch 8 spot workers**, each with a different paper slice:

```bash
# Worker IAM role with S3 read + ECR pull
aws iam create-role --role-name rag-worker-role \
  --assume-role-policy-document file://<(cat <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
)
aws iam attach-role-policy --role-name rag-worker-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess
aws iam attach-role-policy --role-name rag-worker-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam attach-role-policy --role-name rag-worker-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonEC2ReadOnlyAccess
aws iam create-instance-profile --instance-profile-name rag-worker-profile
aws iam add-role-to-instance-profile --instance-profile-name rag-worker-profile \
  --role-name rag-worker-role

# 8 workers × 3750 papers each
PAPERS_PER_WORKER=3750
for i in 0 1 2 3 4 5 6 7; do
  START=$((i * PAPERS_PER_WORKER))
  END=$(( (i+1) * PAPERS_PER_WORKER ))

  aws ec2 run-instances \
    --image-id $AMI --instance-type c5.xlarge \
    --key-name rag-bulk-key --security-group-ids $SG \
    --iam-instance-profile Name=rag-worker-profile \
    --instance-market-options 'MarketType=spot' \
    --user-data file://worker_userdata.sh \
    --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=100}' \
    --tag-specifications "ResourceType=instance,Tags=[
      {Key=Name,Value=rag-worker-$i},
      {Key=WorkerID,Value=w$i},
      {Key=Start,Value=$START},
      {Key=End,Value=$END}]" \
    --instance-initiated-shutdown-behavior terminate
done
```

c5.xlarge = 4 vCPU, 8 GiB RAM, $0.17/hr on-demand, ~$0.05/hr spot. With 8 workers, each chews through 3,750 papers. At ~2s/paper on x86 with all cores dedicated: **~2 hours per worker, all in parallel**.

Budget: 8 × 2 hr × $0.05 = **$0.80 in worker compute**.

---

## Step 5 — Monitor progress

From your Jetson, port-forward to the cloud Milvus and run a little monitor:

```bash
# Open tunnel: localhost:29530 → cloud Milvus:19530
ssh -N -L 29530:localhost:19530 -i ~/.ssh/rag-bulk-key.pem \
  ec2-user@$MILVUS_PUBLIC &
TUNNEL_PID=$!

# In another terminal: watch entity count
while true; do
  docker run --rm --network host rag-tests:latest python3 -c "
from pymilvus import connections, Collection
connections.connect(host='localhost', port='29530')
c = Collection('text_chunks'); c.load()
print(f'chunks: {c.num_entities}')"
  sleep 60
done
```

You should see the count climb toward ~4.5M. When the 8 worker instances all hit `Terminated` (spot workers self-shutdown), the job is done.

```bash
# Check worker states
aws ec2 describe-instances \
  --filters "Name=tag:Name,Values=rag-worker-*" \
  --query 'Reservations[].Instances[].[Tags[?Key==`Name`].Value|[0],State.Name]' \
  --output table
```

---

## Step 6 — Export the data back to your Jetson

Once the cloud ingest is done, dump the collection to Parquet and pull it down.

On the Milvus host:

```bash
ssh -i ~/.ssh/rag-bulk-key.pem ec2-user@$MILVUS_PUBLIC
docker run --rm -v /tmp/export:/out --network host \
  ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/rag-bulk:latest \
  python3 -c "
from pymilvus import connections, Collection
import pyarrow as pa, pyarrow.parquet as pq, os

connections.connect(host='localhost', port='19530')
c = Collection('text_chunks'); c.load()

BATCH = 5000
iterator = c.query_iterator(
    expr='paper_id != \"\"',
    output_fields=['id','paper_id','chunk_text','section_title',
                   'chunk_index','embedding','page_number','created_at'],
    batch_size=BATCH,
)
rows = []
while True:
    batch = iterator.next()
    if not batch: break
    rows.extend(batch)
    if len(rows) >= 50_000:
        # flush every 50k to keep memory bounded
        pq.write_table(pa.Table.from_pylist(rows),
                       f'/out/part_{len(rows)}.parquet')
        rows = []
iterator.close()
if rows:
    pq.write_table(pa.Table.from_pylist(rows), '/out/part_final.parquet')
"

# Upload to S3
aws s3 sync /tmp/export s3://${BUCKET}/export/
```

On your Jetson:

```bash
# Download Parquet
mkdir -p data/milvus_export
aws s3 sync s3://${BUCKET}/export/ data/milvus_export/
du -sh data/milvus_export/   # ~2-3 GB
```

---

## Step 7 — Import into your Jetson's Milvus

Write a small importer (or use Milvus's native `bulk_insert`):

```python
# scripts/import_from_parquet.py
import pyarrow.parquet as pq
from pathlib import Path
from pymilvus import connections, Collection
from src.common.milvus_utils import create_text_chunks_collection

connections.connect(host='milvus-standalone', port='19530')
col = create_text_chunks_collection()

BATCH = 1000
buf = []
for parquet_file in sorted(Path('data/milvus_export').glob('*.parquet')):
    table = pq.read_table(parquet_file)
    for row in table.to_pylist():
        buf.append(row)
        if len(buf) >= BATCH:
            col.insert([[r[k] for r in buf] for k in
                ['id','paper_id','chunk_text','section_title',
                 'chunk_index','embedding','page_number','created_at']])
            buf = []
if buf:
    col.insert([[r[k] for r in buf] for k in
        ['id','paper_id','chunk_text','section_title',
         'chunk_index','embedding','page_number','created_at']])
col.flush()
print(f'chunks: {col.num_entities}')
```

Run it:
```bash
docker run --rm --network bigdata_project_default -v $(pwd):/app -w /app \
  -e MILVUS_HOST=milvus-standalone \
  rag-tests python3 scripts/import_from_parquet.py
```

This runs at full local speed (no embedding — vectors are already computed). Expect ~30 min for 4.5M records.

Test a query against your Jetson's local Milvus:

```bash
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"object detection","top_k":10}' | jq .sources[0:5]
```

Now you should see recent papers on YOLO, Faster-RCNN, etc.

---

## Step 8 — Tear down AWS

**Critical.** Don't leave EC2 running.

```bash
# Terminate Milvus host
aws ec2 terminate-instances --instance-ids $MILVUS_ID

# Workers self-terminate, but double-check
aws ec2 describe-instances \
  --filters "Name=tag:Name,Values=rag-worker-*" "Name=instance-state-name,Values=running" \
  --query 'Reservations[].Instances[].InstanceId' --output text | \
  xargs -r aws ec2 terminate-instances --instance-ids

# Clean up
aws ec2 delete-security-group --group-id $SG
aws ec2 delete-key-pair --key-name rag-bulk-key
rm ~/.ssh/rag-bulk-key.pem

# Optional — keep S3 for a bit in case you want to re-run
aws s3 rm s3://${BUCKET} --recursive   # when ready to delete
aws s3 rb s3://${BUCKET}

# ECR: keep or delete
aws ecr delete-repository --repository-name rag-bulk --force
```

Verify nothing is still billing:
```bash
aws ec2 describe-instances \
  --query 'Reservations[].Instances[?State.Name!=`terminated`].[InstanceId,State.Name,InstanceType]' \
  --output table
```

Should return empty.

---

## Expected timeline

| Phase | Duration |
|---|---|
| S3 upload (58 GB) | 30–60 min (home upload) |
| ECR image push | 10 min |
| Milvus host boot + install | 5 min |
| Spot worker launch | 2 min |
| **Ingest (parallel, ~4.5M embeddings)** | **~1–2 hr** |
| Parquet export + download | 30 min |
| Jetson import | 30 min |
| **Total** | **~3–4 hours** |

## Cost breakdown

| Item | Cost |
|---|---|
| S3 storage (58 GB × 1 week) | $0.40 |
| EC2 Milvus (r5.xlarge × 4 hr) | $1.00 |
| EC2 spot workers (c5.xlarge × 8 × 2 hr) | $0.80 |
| Data egress (export ~3 GB to home) | $0.27 |
| ECR storage | $0.20 |
| **Total** | **~$3–5** |

## Troubleshooting

**Workers can't reach Milvus:**
- Confirm `$MILVUS_IP` in user-data is the **private** IP, not public
- Confirm the security group allows port 19530 inbound from itself (self-referencing rule)

**Spot instance got reclaimed mid-job:**
- The paper slice it was processing got partially done
- Simply re-launch a new spot worker with the same `--start`/`--end` tags — duplicates will have the same `b_{pid}_{chunk_idx}` IDs so you'll get duplicate keys. Either (a) use upsert instead of insert, or (b) drop the range from Milvus first and retry.

**Milvus disk fills up:**
- 4.5M × 384 floats × 4 bytes = ~7 GB vectors. Plus minio doubles it. r5.xlarge's 100 GB volume is fine, but if you bumped chunk_size or processed multiple runs, give it 200 GB.

**Ingest rate is much slower than expected:**
- Workers are competing for the same NIC reading PDFs from S3. Pre-`aws s3 sync` to each worker's local disk before starting the bulk job.
- Each worker should use 4 CPU threads for embedding — verify with `htop` via SSH.

**You want continuous ingest later (not one-shot):**
- Switch from the "launch + terminate" pattern to an ECS service with SQS queue of paper IDs. Out of scope here, but the `bulk_chunk_all.py` script is already written to accept a slice, so adapting it to pull from SQS is ~30 LOC.

---

## What stays on your Jetson

After teardown:
- All 4.5M vectors imported into local Milvus (`text_chunks` collection)
- The 1,238 visual summaries you already have (untouched)
- Your `auditor-agent` at `http://192.168.0.72:8000` — just answers much better queries
- Zero ongoing AWS cost

The whole thing is designed as a "batch job" — you pay once to populate the DB, then operate locally.
