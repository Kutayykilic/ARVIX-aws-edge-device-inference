#!/bin/bash
# AWS Milvus-server user-data — Ubuntu 22.04 r5.xlarge.
# Brings up Milvus 2.3.4 standalone via official docker-compose.
set -euo pipefail
exec > >(tee /var/log/milvus-boot.log) 2>&1

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    docker.io docker-compose-v2 awscli curl

systemctl enable --now docker

mkdir -p /opt/milvus
cd /opt/milvus
curl -sSL -o docker-compose.yml \
    https://github.com/milvus-io/milvus/releases/download/v2.3.4/milvus-standalone-docker-compose.yml

docker compose up -d

# Wait for healthy
for i in {1..60}; do
    if curl -sf http://localhost:9091/healthz 2>/dev/null; then
        echo "Milvus healthy after $((i*5))s"
        break
    fi
    sleep 5
done

echo "=== Milvus standalone up on $(curl -s http://169.254.169.254/latest/meta-data/local-ipv4) ==="
