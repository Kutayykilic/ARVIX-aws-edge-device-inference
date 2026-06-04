#!/bin/bash
# AWS spot-worker user-data script. Substitute __START__, __END__, __WORKER_ID__,
# __MILVUS_HOST__, __S3_BUCKET__ before launch.
set -euo pipefail
exec > >(tee /var/log/worker.log) 2>&1

START=__START__
END=__END__
WORKER_ID=__WORKER_ID__
MILVUS_HOST=__MILVUS_HOST__
S3_BUCKET=__S3_BUCKET__

echo "=== Worker $WORKER_ID booting: papers [$START,$END), milvus=$MILVUS_HOST ==="

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3.10 python3.10-venv python3.10-dev build-essential \
    awscli unzip jq

cd /opt
aws s3 cp "s3://$S3_BUCKET/source/rag_source.tar.gz" .
tar xzf rag_source.tar.gz
rm rag_source.tar.gz

python3.10 -m venv venv
. venv/bin/activate
pip install --quiet --upgrade pip wheel
pip install --quiet \
    pymilvus==2.3.4 \
    sentence-transformers==2.7.0 \
    PyMuPDF==1.23.26 \
    pydantic==2.6.4 \
    pydantic-settings==2.2.1 \
    pyyaml==6.0.1

mkdir -p data/pdfs logs

echo "=== Downloading PDF slice [$START,$END) ==="
python3 -c "
import json
with open('data/metadata.jsonl') as f:
    for i, line in enumerate(f):
        if $START <= i < $END:
            pid = json.loads(line)['paper_id'].replace('/', '_')
            print(pid)
        elif i >= $END:
            break
" > /tmp/pdf_keys.txt

wc -l /tmp/pdf_keys.txt

# Parallel S3 download — 30 workers
cat /tmp/pdf_keys.txt | xargs -P 30 -I{} \
    aws s3 cp "s3://$S3_BUCKET/pdfs/{}.pdf" "data/pdfs/{}.pdf" --quiet --no-progress \
    2>/dev/null || true

DOWNLOADED=$(ls data/pdfs/ | wc -l)
echo "=== Downloaded $DOWNLOADED PDFs ==="

echo "=== Starting bulk chunker ==="
export MILVUS_HOST="$MILVUS_HOST"
export MILVUS_PORT=19530
export PYTHONPATH=/opt

python3 scripts/bulk_chunk_all.py \
    --start "$START" \
    --end "$END" \
    --worker-id "$WORKER_ID" \
    2>&1 | tee logs/bulk_$WORKER_ID.log

echo "=== Worker $WORKER_ID DONE — uploading log ==="
aws s3 cp logs/bulk_$WORKER_ID.log "s3://$S3_BUCKET/worker-logs/bulk_$WORKER_ID.log" || true

# Self-terminate to save cost
INSTANCE_ID=$(curl -s http://169.254.169.254/latest/meta-data/instance-id)
aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" --region us-east-1 || true
