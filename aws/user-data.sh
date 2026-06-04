#!/bin/bash
# Runs on the EC2 instance at first boot.
# Installs Docker, downloads source + snapshot from S3, restores Milvus, starts auditor.
set -xe
exec > /var/log/rag-bootstrap.log 2>&1

# Variables injected by launch.sh via templating
BUCKET="__BUCKET__"
REGION="__REGION__"

# 1. Install packages
dnf install -y docker git tar gzip
systemctl enable --now docker
usermod -aG docker ec2-user

# 2. Install docker compose plugin
mkdir -p /usr/local/lib/docker/cli-plugins
curl -SL https://github.com/docker/compose/releases/download/v2.27.0/docker-compose-linux-x86_64 \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
docker compose version

# 3. Fetch project source from S3
mkdir -p /opt/rag
cd /opt/rag
aws s3 cp "s3://${BUCKET}/rag-source.tar.gz" rag-source.tar.gz --region "${REGION}"
tar xzf rag-source.tar.gz
rm rag-source.tar.gz

# 4. Pre-create the Milvus volumes with the project_ prefix that docker compose expects
# Snapshot was tarred with paths: milvus/, minio/, etcd/
mkdir -p /tmp/milvus-restore
aws s3 cp "s3://${BUCKET}/milvus-snapshot.tar.gz" /tmp/milvus-restore/snap.tar.gz --region "${REGION}"
cd /tmp/milvus-restore
tar xzf snap.tar.gz
rm snap.tar.gz

# Create named volumes matching docker-compose.demo.yml
docker volume create bigdata_project_milvus_data
docker volume create bigdata_project_milvus_minio_data
docker volume create bigdata_project_milvus_etcd_data

# Copy data into the volumes via a helper container
docker run --rm \
  -v bigdata_project_milvus_data:/dst \
  -v /tmp/milvus-restore/milvus:/src:ro \
  alpine sh -c "cp -a /src/. /dst/"
docker run --rm \
  -v bigdata_project_milvus_minio_data:/dst \
  -v /tmp/milvus-restore/minio:/src:ro \
  alpine sh -c "cp -a /src/. /dst/"
docker run --rm \
  -v bigdata_project_milvus_etcd_data:/dst \
  -v /tmp/milvus-restore/etcd:/src:ro \
  alpine sh -c "cp -a /src/. /dst/"

rm -rf /tmp/milvus-restore

# 5. Start the demo stack
cd /opt/rag/aws
docker compose -f docker-compose.demo.yml up -d --build

# 6. Mark ready
echo "READY $(date -u +%FT%TZ)" > /opt/rag/READY
